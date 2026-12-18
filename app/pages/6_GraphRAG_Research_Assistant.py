import re
import os
import json
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from collections import defaultdict


load_dotenv()

st.set_page_config(
    page_title="GraphRAG Research Assistant",
    page_icon="🧠",
    layout="wide"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
INDEX_NAME = "paper_embedding_index"


# ==========================================
# 1. CONNECTIONS AND MODEL
# ==========================================

@st.cache_resource
def get_driver():
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise ValueError("Missing NEO4J_PASSWORD")

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(
            os.getenv("NEO4J_USER", "neo4j"),
            password
        )
    )
    driver.verify_connectivity()
    return driver


@st.cache_resource
def get_embedder():
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def run_query(cypher, params=None):
    with get_driver().session(
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    ) as session:
        return [
            dict(record)
            for record in session.run(
                cypher, params or {}
            )
        ]


# ==========================================
# 2. VECTOR SEARCH AND GRAPH EXPANSION
# ==========================================

@st.cache_data(ttl=300, show_spinner=False)
def retrieve_graph(question, top_k):
    embedding = get_embedder().encode(
        question,
        normalize_embeddings=True
    ).tolist()

    cypher = """
    CALL db.index.vector.queryNodes(
        $index_name, $top_k, $embedding
    )
    YIELD node AS p, score

    RETURN
        p.paper_id AS paper_id,
        p.title AS title,
        p.year AS year,
        p.doi AS doi,
        p.abstract AS abstract,
        score AS similarity,

        [(a:Author)-[:AUTHORED]->(p) |
            {
                id: a.author_id,
                name: a.name,
                community: a.community_id
            }
        ][..5] AS authors,

        [(p)-[:HAS_TOPIC]->(t:Topic) |
            {
                id: t.topic_id,
                name: t.name
            }
        ][..5] AS topics,

        [(p)-[:CITES]->(c:Paper) |
            {
                id: c.paper_id,
                title: c.title
            }
        ][..3] AS citations

    ORDER BY similarity DESC
    """

    records = run_query(
        cypher,
        {
            "index_name": INDEX_NAME,
            "top_k": top_k,
            "embedding": embedding
        }
    )

    # Đánh dấu mỗi Paper để có thể dẫn nguồn.
    for i, paper in enumerate(records, 1):
        paper["reference"] = f"P{i}"

    return records


# ==========================================
# 3. BUILD CONTEXT FOR LLM
# ==========================================

def build_context(papers):
    context = []

    for p in papers:
        context.append({
            "reference": p["reference"],
            "paper_id": p["paper_id"],
            "title": p["title"],
            "year": p["year"],
            "similarity": round(
                float(p["similarity"]), 4
            ),
            "abstract_excerpt": (
                p["abstract"] or ""
            )[:150],
            "authors": [
                {
                    "name": a["name"],
                    "community": a["community"]
                }
                for a in p["authors"][:3]
            ],
            "topics": [
                t["name"] for t in p["topics"][:3]
            ],
            "cited_papers": [
                c["title"] for c in p["citations"][:1]
            ]
        })

    return context


# ==========================================
# 4. STREAM LLM RESPONSE
# ==========================================
def find_shared_authors(papers):
    author_papers = defaultdict(lambda: {
        "name": "",
        "papers": []
    })

    for paper in papers:
        for author in paper["authors"]:
            author_id = author["id"]
            author_papers[author_id]["name"] = author["name"]
            author_papers[author_id]["papers"].append(
                paper["reference"]
            )

    return [
        {
            "author": data["name"],
            "appears_in": sorted(set(data["papers"]))
        }
        for data in author_papers.values()
        if len(set(data["papers"])) >= 2
    ]

def stream_ollama(question, context):
    system_prompt = """
Bạn là trợ lý phân tích mạng nghiên cứu học thuật.

QUY TẮC BẮT BUỘC:
1. Chỉ sử dụng bằng chứng trong GRAPH_CONTEXT.
2. Không tự tạo tên tác giả, bài báo, chủ đề
   hay mã cộng đồng.
3. Trả lời bằng tiếng Việt.
4. Khi nêu thông tin về bài báo, dẫn nguồn
   bằng mã [P1], [P2], ... tương ứng.
5. Chỉ nêu quan hệ tác giả/chủ đề/trích dẫn
   nếu có bằng chứng rõ ràng trong context.
6. Không suy đoán rằng hai tác giả có cộng tác
   chỉ vì cùng community_id.
7. Similarity là độ tương đồng ngữ nghĩa,
   không phải xác suất đúng hoặc độ uy tín.
8. Nếu thiếu dữ liệu, phải nói rõ giới hạn.
9. Trả lời bằng tiếng Việt trong khoảng 100–130 từ.
    Chỉ nêu 2–3 công trình nổi bật, các tác giả
    được xác minh và mối liên hệ trực tiếp có bằng chứng.
    Không thêm đoạn mở đầu hoặc kết luận chung chung.
10. Không hiển thị quá trình suy nghĩ.
"""

    system_prompt += """
        QUY TẮC DIỄN GIẢI ĐỒ THỊ:
        - community_id là thuộc tính của Author,
        không phải của Paper.
        - Không nói "Paper thuộc cộng đồng X".
        Hãy nói "Các tác giả của Paper thuộc
        cộng đồng X" nếu dữ liệu hỗ trợ.
        - Chỉ được nói "không tìm thấy trong dữ liệu
        truy xuất", không khẳng định một quan hệ
        hoàn toàn không tồn tại trong toàn corpus.
        - Giữ nguyên tiêu đề bài báo khi trích dẫn.
        - Không suy ra phương pháp, kết quả hoặc
        đóng góp cụ thể nếu chỉ có tiêu đề.
    """


    user_prompt = (
        "/no_think\n"
        "QUESTION:\n"
        + question
        + "\n\nGRAPH_CONTEXT:\n"
        + json.dumps(
            context,
            ensure_ascii=False,
            default=str
        )
        + "\n\nHãy trả lời câu hỏi dựa trên "
          "các bằng chứng đã cung cấp."
    )

    
    
    payload = {
    "model": OLLAMA_MODEL,
    "messages": [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ],
    "stream": True,
    "options": {
        "temperature": 0,
        "num_ctx": 4096,
        "num_predict": 650
    }
}




    with requests.post(
        OLLAMA_URL,
        json=payload,
        stream=True,
        timeout=(10, 600)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue

            data = json.loads(line)

            chunk = data.get(
                "message", {}
            ).get("content", "")

            if chunk:
                yield chunk

            
            if data.get("done"):
                reason = data.get("done_reason", "unknown")

                if reason != "stop":
                    yield (
                        "\n\n⚠️ Phản hồi có thể chưa hoàn chỉnh. "
                        f"Nguyên nhân kết thúc: {reason}"
                    )

                break



# ==========================================
# 5. INTERFACE
# ==========================================

st.title("🧠 GraphRAG Research Assistant")

st.caption(
    "Semantic Search + Neo4j Graph Expansion "
    "+ Qwen3 1.7B | Group 18"
)

st.markdown(
    "Đặt câu hỏi về các công trình nghiên cứu. "
    "Hệ thống sẽ tìm kiếm theo ngữ nghĩa, "
    "mở rộng quan hệ trên đồ thị và dùng AI "
    "để phân tích bằng chứng."
)

st.info(
    "Gợi ý: nhập câu hỏi bằng tiếng Anh để "
    "tìm kiếm hiệu quả hơn với MiniLM-L6-v2. "
    "AI vẫn trả lời bằng tiếng Việt."
)

examples = [
    "Graph neural networks for recommendation systems",
    "Knowledge graph based recommendation methods",
    "Collaborative filtering and deep learning",
    "Graph mining and community detection",
]

selected_example = st.selectbox(
    "Example research question",
    ["Custom question"] + examples
)

default_question = (
    "" if selected_example == "Custom question"
    else selected_example
)

with st.form("graphrag_form"):
    question = st.text_area(
        "Your research question",
        value=default_question,
        height=100,
        placeholder="Enter a research question..."
    )

    top_k = st.slider(
        "Number of retrieved papers",
        min_value=3,
        max_value=8,
        value=3
    )

    submitted = st.form_submit_button(
        "🔍 Analyze with GraphRAG",
        type="primary",
        use_container_width=True
    )

if not submitted:
    st.stop()

question = question.strip()

if not question:
    st.warning("Hãy nhập câu hỏi nghiên cứu.")
    st.stop()


# ==========================================
# 6. RETRIEVE EVIDENCE
# ==========================================

try:
    with st.spinner(
        "Searching Neo4j Knowledge Graph..."
    ):
        papers = retrieve_graph(
            question, top_k
        )

except Exception as e:
    st.error(f"Graph retrieval error: {e}")
    st.stop()

if not papers:
    st.warning("Không tìm thấy Paper phù hợp.")
    st.stop()

st.divider()

st.subheader("Retrieved research evidence")

c1, c2 = st.columns(2)
c1.metric("Retrieved papers", len(papers))
c2.metric(
    "Top similarity",
    f"{papers[0]['similarity']:.4f}"
)


summary_df = pd.DataFrame([
    {
        "Reference": p["reference"],
        "Paper": p["title"],
        "Year": p["year"],
        "Similarity": round(
            p["similarity"], 4
        ),
        "Authors": len(p["authors"]),
        "Topics": len(p["topics"]),
        "Communities": ", ".join(
            str(c)
            for c in sorted({
                a["community"]
                for a in p["authors"]
                if a["community"] is not None
            })
        ) or "N/A"
    }
    for p in papers
])


st.dataframe(
    summary_df,
    hide_index=True,
    use_container_width=True
)


# ==========================================
# 7. SHOW GRAPH EVIDENCE
# ==========================================

st.subheader("Graph expansion details")

for p in papers:
    with st.expander(
        f"[{p['reference']}] {p['title']}"
    ):
        st.write("**Year:**", p["year"])
        st.write(
            "**Similarity:**",
            round(p["similarity"], 4)
        )

        st.markdown("**Authors and communities:**")
        for a in p["authors"]:
            st.write(
                f"- {a['name']} "
                f"(Community {a['community']})"
            )

        st.markdown("**Research topics:**")
        for t in p["topics"]:
            st.write(f"- {t['name']}")

        st.markdown("**Cited papers in corpus:**")
        if p["citations"]:
            for c in p["citations"]:
                st.write(f"- {c['title']}")
        else:
            st.write(
                "No internal citation evidence retrieved."
            )

        if p["doi"]:
            st.write("**DOI:**", p["doi"])


# ==========================================
# 8. GENERATE AI ANSWER
# ==========================================

st.divider()
st.subheader("AI research analysis")

context = build_context(papers)


context = {
    "retrieved_papers": context,
    "authors_in_multiple_papers": find_shared_authors(papers)
}


try:
    with st.spinner(
        "Qwen is analyzing graph evidence..."
    ):
        
        answer = st.write_stream(
            stream_ollama(question, context)
        )

        if not isinstance(answer, str):
            answer = str(answer)

        valid_refs = {
            p["reference"] for p in papers
        }

        used_refs = set(
            re.findall(r"\[(P\d+)\]", answer)
        )

        invalid_refs = used_refs - valid_refs

        if invalid_refs:
            st.error(
                "AI đã dẫn mã nguồn không tồn tại: "
                + ", ".join(sorted(invalid_refs))
            )
        elif not used_refs:
            st.warning(
                "AI chưa dẫn nguồn Paper bằng [P1], [P2]..."
            )
        else:
            st.success(
                "Các mã nguồn AI sử dụng đều tồn tại "
                "trong dữ liệu truy xuất."
            )

except requests.exceptions.RequestException as e:
    st.error(f"Ollama connection error: {e}")
except Exception as e:
    st.error(f"LLM generation error: {e}")


# ==========================================
# 9. EXPLAINABILITY
# ==========================================

with st.expander("View GraphRAG context (JSON)"):
    st.json(context)

st.caption(
    "GraphRAG V2 | Vector retrieval + "
    "multi-relational graph expansion + LLM. "
    "Answers require verification against "
    "retrieved evidence."
)
