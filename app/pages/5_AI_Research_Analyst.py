
import os
import json
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

st.set_page_config(
    page_title="AI Research Analyst",
    page_icon="🧠",
    layout="wide"
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:1.7b"


# ==========================================
# 1. NEO4J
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


def query(cypher, params=None):
    with get_driver().session(
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    ) as session:
        return [
            dict(r)
            for r in session.run(cypher, params or {})
        ]


# ==========================================
# 2. PAGE HEADER
# ==========================================

st.title("🧠 AI Research Analyst")

st.caption(
    "Evidence-grounded academic analysis "
    "| Neo4j + Qwen3 1.7B | Group 18"
)

st.markdown(
    "AI phân tích mối liên hệ giữa hai chủ đề "
    "nghiên cứu dựa trên dữ liệu đồ thị thực tế."
)

st.info(
    "V1 sử dụng truy vấn Cypher có kiểm soát "
    "và LLM để diễn giải kết quả. "
    "Vector retrieval sẽ được tích hợp ở V2."
)


# ==========================================
# 3. TOPIC SELECTION
# ==========================================

topics = query("""
    MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
    RETURN t.topic_id AS id,
           t.name AS name,
           count(DISTINCT p) AS papers
    ORDER BY papers DESC, name
""")

topic_map = {t["id"]: t["name"] for t in topics}
topic_ids = list(topic_map.keys())

if len(topic_ids) < 2:
    st.error("Không đủ Topic trong Neo4j.")
    st.stop()


def find_index(keyword, fallback):
    for i, tid in enumerate(topic_ids):
        if keyword.lower() in topic_map[tid].lower():
            return i
    return fallback


with st.form("ai_analysis_form"):

    col1, col2 = st.columns(2)

    with col1:
        topic_a = st.selectbox(
            "Topic A",
            topic_ids,
            index=find_index("Recommender Systems", 0),
            format_func=lambda x: topic_map[x]
        )

    with col2:
        topic_b = st.selectbox(
            "Topic B",
            topic_ids,
            index=find_index("Advanced Graph Neural", 1),
            format_func=lambda x: topic_map[x]
        )

    submitted = st.form_submit_button(
        "Analyze with AI",
        type="primary",
        use_container_width=True
    )

if not submitted:
    st.stop()

if topic_a == topic_b:
    st.warning("Hãy chọn hai chủ đề khác nhau.")
    st.stop()

params = {
    "topic_a": topic_a,
    "topic_b": topic_b
}


# ==========================================
# 4. MULTI-HOP RETRIEVAL
# ==========================================

try:
    # Tác giả liên quan đến cả 2 chủ đề
    shared_authors = query("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
              -[:HAS_TOPIC]->(t:Topic)
        WHERE t.topic_id IN [$topic_a, $topic_b]

        WITH a,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $topic_a
                 THEN p.paper_id
             END) AS pa,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $topic_b
                 THEN p.paper_id
             END) AS pb

        WHERE size(pa) > 0 AND size(pb) > 0

        RETURN count(a) AS total
    """, params)[0]["total"]

    # Bài báo gắn cả hai Topic
    shared_papers = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->
              (:Topic {topic_id: $topic_a})

        MATCH (p)-[:HAS_TOPIC]->
              (:Topic {topic_id: $topic_b})

        RETURN
            p.paper_id AS id,
            p.title AS title,
            p.year AS year,
            p.citation_count AS citations

        ORDER BY citations DESC, title
        LIMIT 8
    """, params)

    shared_paper_count = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->
              (:Topic {topic_id: $topic_a})
        MATCH (p)-[:HAS_TOPIC]->
              (:Topic {topic_id: $topic_b})

        RETURN count(DISTINCT p) AS total
    """, params)[0]["total"]

    # Tác giả có nhiều bài thuộc 2 chủ đề
    top_authors = query("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
              -[:HAS_TOPIC]->(t:Topic)
        WHERE t.topic_id IN [$topic_a, $topic_b]

        WITH a,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $topic_a
                 THEN p.paper_id
             END) AS pa,
             collect(DISTINCT CASE
                 WHEN t.topic_id = $topic_b
                 THEN p.paper_id
             END) AS pb

        WITH a, pa, pb,
             size(pa) AS count_a,
             size(pb) AS count_b

        WHERE count_a > 0 AND count_b > 0

        RETURN
            a.author_id AS id,
            a.name AS name,
            count_a AS papers_a,
            count_b AS papers_b,
            a.community_id AS community,
            a.collaboration_degree AS degree

        ORDER BY count_a + count_b DESC, name
        LIMIT 8
    """, params)

except Exception as e:
    st.error(f"Neo4j retrieval failed: {e}")
    st.stop()


# ==========================================
# 5. SHOW GRAPH EVIDENCE
# ==========================================

st.subheader("Graph retrieval results")

c1, c2 = st.columns(2)

c1.metric("Shared authors", shared_authors)
c2.metric("Shared papers", shared_paper_count)

tab1, tab2 = st.tabs([
    "Research papers",
    "Researchers"
])

with tab1:
    if shared_papers:
        st.dataframe(
            pd.DataFrame(shared_papers)[[
                "title", "year", "citations"
            ]],
            hide_index=True,
            use_container_width=True
        )
    else:
        st.info("Không tìm thấy bài báo giao thoa.")

with tab2:
    if top_authors:
        st.dataframe(
            pd.DataFrame(top_authors)[[
                "name",
                "papers_a",
                "papers_b",
                "community",
                "degree"
            ]],
            hide_index=True,
            use_container_width=True
        )

st.caption(
    "Multi-hop retrieval: "
    "Topic ← Paper ← Author → Paper → Topic. "
    "Bảng chỉ hiển thị tối đa 8 kết quả dẫn đầu."
)


# ==========================================
# 6. BUILD GROUNDED CONTEXT
# ==========================================

context = {
    "topic_a": topic_map[topic_a],
    "topic_b": topic_map[topic_b],
    "shared_authors": shared_authors,
    "shared_papers": shared_paper_count,
    "top_authors": top_authors,
    "evidence_papers": shared_papers
}

question = (
    f"Phân tích sự giao thoa giữa "
    f"{topic_map[topic_a]} và {topic_map[topic_b]}. "
    "Có bao nhiêu tác giả, bài báo giao thoa? "
    "Những công trình và tác giả nào đáng chú ý?"
)

system_prompt = """
Bạn là trợ lý phân tích mạng nghiên cứu khoa học.

QUY TẮC:
1. Chỉ sử dụng dữ liệu trong GRAPH_CONTEXT.
2. Không tự tạo tên tác giả, bài báo hoặc số liệu.
3. Nếu thiếu bằng chứng, phải nói rõ.
4. Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu.
5. Nêu số tác giả và số bài báo giao thoa.
6. Nêu tối đa 3 tác giả và 3 bài báo tiêu biểu.
7. Giải thích rằng danh sách chỉ phản ánh corpus.
8. Không coi số bài báo là bằng chứng về
   mức ảnh hưởng hay chất lượng nghiên cứu.
9. Không hiển thị quá trình suy nghĩ nội bộ.
"""

user_prompt = (
    "QUESTION:\n"
    + question
    + "\n\nGRAPH_CONTEXT:\n"
    + json.dumps(
        context,
        ensure_ascii=False,
        default=str
    )
)


# ==========================================
# 7. CALL OLLAMA
# ==========================================

st.divider()
st.subheader("AI research analysis")

with st.spinner("AI đang phân tích bằng chứng từ Neo4j..."):

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": "/no_think\n" + user_prompt
                    }
                ],
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 4096,
                    "num_predict": 320
                }
            },
            timeout=(10, 180)
        )

        response.raise_for_status()

        answer = response.json().get(
            "message", {}
        ).get("content", "")

        if answer.strip():
            st.markdown(answer)
        else:
            st.warning("LLM không trả về nội dung.")

    except requests.exceptions.RequestException as e:
        st.error(f"Ollama error: {e}")


# ==========================================
# 8. EXPLAINABILITY
# ==========================================

with st.expander("View retrieved graph context"):
    st.json(context)

st.caption(
    "AI Research Analyst V1 | "
    "Neo4j retrieval + Qwen3 1.7B. "
    "AI-generated explanations must be checked "
    "against the evidence tables above."
)
