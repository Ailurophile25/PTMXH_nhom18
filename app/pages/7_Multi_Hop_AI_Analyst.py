import os
import json
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

st.set_page_config(
    page_title="Multi-hop AI Analyst",
    page_icon="🔗",
    layout="wide"
)

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# ==========================================
# 1. DATABASE CONNECTION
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


def run_query(cypher, params=None):
    with get_driver().session(
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    ) as session:
        return [
            dict(row)
            for row in session.run(cypher, params or {})
        ]


@st.cache_data(ttl=300)
def get_topics():
    return run_query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        RETURN
            t.topic_id AS id,
            t.name AS name,
            count(DISTINCT p) AS papers
        ORDER BY papers DESC, name
    """)


@st.cache_data(ttl=300)
def get_authors():
    return run_query("""
        MATCH (a:Author)
        WHERE a.component_id = 6
          AND a.author_id IS NOT NULL
        RETURN
            a.author_id AS id,
            coalesce(a.name, a.author_id) AS name
        ORDER BY name, id
    """)


# ==========================================
# 2. ANALYSIS FUNCTIONS
# ==========================================

def analyze_topics(topic_a, topic_b):
    params = {
        "a": topic_a,
        "b": topic_b
    }

    stats = run_query("""
        MATCH (p:Paper)
        WHERE EXISTS {
            MATCH (p)-[:HAS_TOPIC]->
                  (:Topic {topic_id: $a})
        }
        AND EXISTS {
            MATCH (p)-[:HAS_TOPIC]->
                  (:Topic {topic_id: $b})
        }
        RETURN count(DISTINCT p) AS shared_papers
    """, params)[0]

    authors = run_query("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
              -[:HAS_TOPIC]->(t:Topic)
        WHERE t.topic_id IN [$a, $b]

        WITH a,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $a
                 THEN p.paper_id
             END) AS pa,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $b
                 THEN p.paper_id
             END) AS pb

        WHERE size(pa) > 0 AND size(pb) > 0

        WITH a, pa, pb,
             size(pa) AS count_a,
             size(pb) AS count_b

        RETURN
            a.author_id AS id,
            a.name AS name,
            count_a AS papers_a,
            count_b AS papers_b,
            size([
                x IN pa WHERE x IN pb
            ]) AS shared_papers,
            a.community_id AS community,
            a.collaboration_degree AS degree

        ORDER BY papers_a + papers_b DESC, name
    """, params)

    papers = run_query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->
              (:Topic {topic_id: $a})
        MATCH (p)-[:HAS_TOPIC]->
              (:Topic {topic_id: $b})

        RETURN DISTINCT
            p.paper_id AS id,
            p.title AS title,
            p.year AS year,
            p.citation_count AS citations

        ORDER BY citations DESC, title
        LIMIT 5
    """, params)

    community_counts = {}

    for author in authors:
        cid = author["community"]
        if cid is not None:
            key = str(cid)
            community_counts[key] = (
                community_counts.get(key, 0) + 1
            )

    top_communities = sorted(
        community_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    return {
        "analysis_type": "cross_topic",
        "topic_a_id": topic_a,
        "topic_b_id": topic_b,
        "shared_authors": len(authors),
        "shared_papers": stats["shared_papers"],
        "authors": authors[:8],
        "papers": papers,
        "top_communities": [
            {
                "community_id": cid,
                "shared_authors": n
            }
            for cid, n in top_communities
        ],
        "query_path": (
            "Topic <- HAS_TOPIC - Paper "
            "<- AUTHORED - Author "
            "- AUTHORED -> Paper "
            "- HAS_TOPIC -> Topic"
        ),
        "scope": "Existing Neo4j corpus"
    }


def analyze_author_path(source_id, target_id):
    params = {
        "source": source_id,
        "target": target_id
    }

    paths = run_query("""
        MATCH (a:Author {author_id: $source})
        MATCH (b:Author {author_id: $target})

        MATCH path = shortestPath(
            (a)-[:CO_AUTHORED_WITH*..13]-(b)
        )

        RETURN
            length(path) AS hops,
            [n IN nodes(path) | {
                id: n.author_id,
                name: n.name,
                community: n.community_id
            }] AS authors
    """, params)

    if not paths:
        return {
            "analysis_type": "author_path",
            "found": False,
            "message": "No path found within 13 hops"
        }

    path = paths[0]
    steps = []

    for i in range(len(path["authors"]) - 1):
        a = path["authors"][i]
        b = path["authors"][i + 1]

        evidence = run_query("""
            MATCH (a:Author {author_id: $a})
                  -[:AUTHORED]->(p:Paper)
                  <-[:AUTHORED]-
                  (b:Author {author_id: $b})

            RETURN DISTINCT
                p.paper_id AS id,
                p.title AS title,
                p.year AS year

            ORDER BY year DESC, title
            LIMIT 3
        """, {"a": a["id"], "b": b["id"]})

        steps.append({
            "step": i + 1,
            "author_a": a["name"],
            "author_b": b["name"],
            "shared_papers": evidence
        })

    return {
        "analysis_type": "author_path",
        "found": True,
        "hops": path["hops"],
        "authors_on_path": path["authors"],
        "evidence_steps": steps,
        "query_path": (
            "Author - CO_AUTHORED_WITH - "
            "... - Author"
        ),
        "scope": (
            "Unweighted shortest path in "
            "the largest connected component"
        )
    }


def analyze_trend(topic_id):
    rows = run_query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->
              (t:Topic {topic_id: $topic})

        WHERE p.year IS NOT NULL

        RETURN
            toInteger(p.year) AS year,
            count(DISTINCT p) AS papers

        ORDER BY year
    """, {"topic": topic_id})

    total = sum(r["papers"] for r in rows)

    peak = (
        max(rows, key=lambda x: x["papers"])
        if rows else None
    )

    return {
        "analysis_type": "research_trend",
        "topic_id": topic_id,
        "total_papers_with_year": total,
        "publication_by_year": rows,
        "peak_year": peak,
        "query_path": (
            "Topic <- HAS_TOPIC - Paper -> year"
        ),
        "scope": (
            "Publication counts within the "
            "available corpus; not global trends"
        )
    }


# ==========================================
# 3. OLLAMA
# ==========================================

def generate_answer(question, context):
    system_prompt = """
Bạn là trợ lý phân tích mạng học thuật.

CHỈ sử dụng EVIDENCE_JSON.

QUY TẮC:
1. Trả lời câu hỏi theo số liệu thực tế.
2. Không tự tạo tác giả, Paper, Topic hoặc ID.
3. community_id thuộc về Author, không phải Paper.
4. Một community không nhất thiết tương ứng
   với một chủ đề nghiên cứu.
5. Không coi cùng community là bằng chứng
   hai người đã trực tiếp cộng tác.
6. Nếu có đường đi Author, mô tả từng bước
   và công trình chứng minh quan hệ đó.
7. Nếu phân tích xu hướng, chỉ kết luận
   trong corpus, không suy rộng toàn ngành.
8. Nếu thiếu dữ liệu phải nói rõ giới hạn.
9. Trả lời tiếng Việt khoảng 100-150 từ.
10. Không xuất quá trình suy nghĩ.
"""

    user_prompt = (
        "QUESTION:\n"
        + question
        + "\n\nEVIDENCE_JSON:\n"
        + json.dumps(
            context,
            ensure_ascii=False,
            default=str
        )
    )

    payload = {
        "model": MODEL,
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

        completed = False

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
                completed = True

                if data.get("done_reason") != "stop":
                    yield (
                        "\n\n⚠️ Phản hồi có thể "
                        "chưa hoàn chỉnh: "
                        + str(data.get("done_reason"))
                    )

                break

        if not completed:
            yield (
                "\n\n⚠️ Kết nối kết thúc mà "
                "chưa nhận tín hiệu hoàn tất."
            )


# ==========================================
# 4. USER INTERFACE
# ==========================================

st.title("🔗 Multi-hop AI Research Analyst")

st.caption(
    "GraphRAG V3.1 | Controlled query routing "
    "+ Neo4j + Qwen3 4B Instruct"
)

st.write(
    "Chọn dạng phân tích, nhập hoặc điều chỉnh "
    "câu hỏi rồi xem bằng chứng và câu trả lời AI."
)

analysis_mode = st.selectbox(
    "Analysis mode",
    [
        "Cross-topic analysis",
        "Author connection",
        "Research trends"
    ]
)

topic_rows = get_topics()
topic_map = {
    r["id"]: r["name"]
    for r in topic_rows
}

topic_ids = list(topic_map.keys())


def topic_index(keyword, fallback):
    for i, tid in enumerate(topic_ids):
        if keyword.lower() in topic_map[tid].lower():
            return i
    return min(fallback, len(topic_ids) - 1)


with st.form("analysis_form"):

    if analysis_mode == "Cross-topic analysis":

        left, right = st.columns(2)

        with left:
            topic_a = st.selectbox(
                "Topic A",
                topic_ids,
                index=topic_index(
                    "Recommender Systems", 0
                ),
                format_func=lambda x: topic_map[x]
            )

        with right:
            topic_b = st.selectbox(
                "Topic B",
                topic_ids,
                index=topic_index(
                    "Advanced Graph Neural", 1
                ),
                format_func=lambda x: topic_map[x]
            )

        default_question = (
            "Phân tích sự giao thoa giữa "
            f"{topic_map[topic_a]} và "
            f"{topic_map[topic_b]}. "
            "Những tác giả và cộng đồng nào nổi bật?"
        )

    elif analysis_mode == "Author connection":

        author_rows = get_authors()

        author_map = {
            r["id"]: r["name"]
            for r in author_rows
        }

        author_ids = list(author_map.keys())

        left, right = st.columns(2)

        with left:
            source_id = st.selectbox(
                "Author A",
                author_ids,
                index=0,
                format_func=lambda x: author_map[x]
            )

        with right:
            target_id = st.selectbox(
                "Author B",
                author_ids,
                index=min(100, len(author_ids) - 1),
                format_func=lambda x: author_map[x]
            )

        default_question = (
            "Hai tác giả "
            f"{author_map[source_id]} và "
            f"{author_map[target_id]} "
            "kết nối với nhau như thế nào? "
            "Nêu các tác giả trung gian và "
            "bài báo làm bằng chứng."
        )

    else:
        trend_topic = st.selectbox(
            "Research topic",
            topic_ids,
            index=topic_index(
                "Recommender Systems", 0
            ),
            format_func=lambda x: topic_map[x]
        )

        default_question = (
            "Phân tích số lượng công trình "
            "theo năm về chủ đề "
            f"{topic_map[trend_topic]} "
            "trong corpus hiện tại."
        )

    question = st.text_area(
        "Research question",
        value=default_question,
        height=100
    )

    submitted = st.form_submit_button(
        "Analyze with Multi-hop AI",
        type="primary",
        use_container_width=True
    )


if not submitted:
    st.stop()

if not question.strip():
    st.warning("Hãy nhập câu hỏi.")
    st.stop()

try:
    if analysis_mode == "Cross-topic analysis":
        if topic_a == topic_b:
            st.warning("Chọn hai Topic khác nhau.")
            st.stop()

        evidence = analyze_topics(
            topic_a, topic_b
        )
        evidence["topic_a"] = topic_map[topic_a]
        evidence["topic_b"] = topic_map[topic_b]

    elif analysis_mode == "Author connection":
        if source_id == target_id:
            st.warning("Chọn hai tác giả khác nhau.")
            st.stop()

        evidence = analyze_author_path(
            source_id, target_id
        )

    else:
        evidence = analyze_trend(
            trend_topic
        )
        evidence["topic"] = topic_map[trend_topic]

except Exception as e:
    st.error(f"Neo4j query error: {e}")
    st.stop()


# ==========================================
# 5. EVIDENCE VIEW
# ==========================================

st.divider()
st.subheader("1. Graph retrieval evidence")

st.code(evidence.get("query_path", ""))

if analysis_mode == "Cross-topic analysis":

    c1, c2 = st.columns(2)
    c1.metric(
        "Shared authors",
        evidence["shared_authors"]
    )
    c2.metric(
        "Shared papers",
        evidence["shared_papers"]
    )

    st.markdown("**Top researchers**")
    st.dataframe(
        pd.DataFrame(evidence["authors"]),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("**Top Louvain communities**")
    st.dataframe(
        pd.DataFrame(evidence["top_communities"]),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("**Paper evidence**")
    st.dataframe(
        pd.DataFrame(evidence["papers"]),
        hide_index=True,
        use_container_width=True
    )

elif analysis_mode == "Author connection":

    if not evidence["found"]:
        st.warning(evidence["message"])
        st.stop()

    st.metric(
        "Shortest path (hops)",
        evidence["hops"]
    )

    st.dataframe(
        pd.DataFrame(evidence["authors_on_path"]),
        hide_index=True,
        use_container_width=True
    )

    for step in evidence["evidence_steps"]:
        with st.expander(
            f"Hop {step['step']}: "
            f"{step['author_a']} ↔ "
            f"{step['author_b']}"
        ):
            if step["shared_papers"]:
                st.dataframe(
                    pd.DataFrame(
                        step["shared_papers"]
                    ),
                    hide_index=True,
                    use_container_width=True
                )
            else:
                st.warning(
                    "Không có bài báo chung "
                    "trong dữ liệu truy xuất."
                )

else:
    st.metric(
        "Total papers with year",
        evidence["total_papers_with_year"]
    )

    trend_df = pd.DataFrame(
        evidence["publication_by_year"]
    )

    if not trend_df.empty:
        st.line_chart(
            trend_df.set_index("year")["papers"]
        )

        st.dataframe(
            trend_df,
            hide_index=True,
            use_container_width=True
        )


# ==========================================
# 6. LLM ANALYSIS
# ==========================================

st.divider()
st.subheader("2. AI reasoning and explanation")

try:
    st.write_stream(
        generate_answer(question, evidence)
    )

except requests.exceptions.RequestException as e:
    st.error(f"Ollama error: {e}")

except Exception as e:
    st.error(f"Generation error: {e}")


# ==========================================
# 7. RAW EVIDENCE
# ==========================================

with st.expander("View complete evidence JSON"):
    st.json(evidence)

st.caption(
    "The analysis mode determines the Cypher "
    "retrieval method. AI explains the retrieved "
    "evidence but does not execute arbitrary queries."
)
