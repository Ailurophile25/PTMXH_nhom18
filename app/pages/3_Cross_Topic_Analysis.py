"""Cross-topic Research Intelligence — compatible with the new Neo4j graph.

Schema:
  (a:Author {id,name,community_id,collaboration_degree,core_number})
    -[:AUTHORED]->(p:Paper {id,name,year,citation_count,pagerank})
    -[:HAS_TOPIC]->(t:Topic {id,name})
Paper.pagerank is citation-network PageRank; Author.pagerank is collaboration PageRank.
"""
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

st.set_page_config(page_title="Cross-topic Research Analysis", page_icon="🔀", layout="wide")


@st.cache_resource
def get_driver():
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise ValueError("Missing NEO4J_PASSWORD in .env")
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), password),
    )
    driver.verify_connectivity()
    return driver


@st.cache_data(ttl=300)
def query_df(cypher, params=None):
    with get_driver().session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
        return pd.DataFrame([dict(record) for record in session.run(cypher, params or {})])


st.title("🔀 Cross-topic Research Intelligence")
st.caption("Multi-topic academic research analysis | Group 18")
st.markdown(
    "So sánh hai hướng nghiên cứu và khám phá tác giả, công trình, "
    "cộng đồng học thuật liên quan đến cả hai chủ đề."
)

try:
    topics_df = query_df("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE t.id IS NOT NULL AND t.name IS NOT NULL
        RETURN t.id AS id, t.name AS name, count(DISTINCT p) AS papers
        ORDER BY papers DESC, name
    """)
except Exception as exc:
    st.error(f"Không thể tải Topic từ Neo4j: {exc}")
    st.stop()

if len(topics_df) < 2:
    st.error("Không đủ chủ đề để phân tích.")
    st.stop()

topic_ids = topics_df["id"].tolist()
topic_names = dict(zip(topics_df["id"], topics_df["name"]))


def default_index(keyword, fallback):
    for i, topic in enumerate(topic_ids):
        if keyword.lower() in topic_names[topic].lower():
            return i
    return min(fallback, len(topic_ids) - 1)


col_a, col_b = st.columns(2)
with col_a:
    topic_a = st.selectbox(
        "Research Topic A", topic_ids,
        index=default_index("Recommender Systems", 0),
        format_func=lambda topic: topic_names[topic],
        key="cross_topic_a",
    )
with col_b:
    topic_b = st.selectbox(
        "Research Topic B", topic_ids,
        index=default_index("Advanced Graph Neural", 1),
        format_func=lambda topic: topic_names[topic],
        key="cross_topic_b",
    )

if topic_a == topic_b:
    st.warning("Hãy chọn hai chủ đề khác nhau.")
    st.stop()

params = {"topic_a": topic_a, "topic_b": topic_b}

try:
    # Independent subqueries avoid a Cartesian product and duplicate-paper inflation.
    authors_df = query_df("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE t.id IN [$topic_a, $topic_b]
        WITH a,
             collect(DISTINCT CASE WHEN t.id = $topic_a THEN p.id END) AS papers_a_ids,
             collect(DISTINCT CASE WHEN t.id = $topic_b THEN p.id END) AS papers_b_ids
        WHERE size(papers_a_ids) > 0 AND size(papers_b_ids) > 0
        RETURN
            a.id AS author_id,
            coalesce(a.name, a.id) AS author,
            size(papers_a_ids) AS papers_a,
            size(papers_b_ids) AS papers_b,
            size([pid IN papers_a_ids WHERE pid IN papers_b_ids]) AS shared_papers,
            a.community_id AS community,
            a.collaboration_degree AS degree,
            a.core_number AS k_core,
            a.pagerank AS author_pagerank
        ORDER BY papers_a + papers_b DESC, author
    """, params)

    shared_papers_df = query_df("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(ta:Topic {id: $topic_a})
        MATCH (p)-[:HAS_TOPIC]->(tb:Topic {id: $topic_b})
        RETURN DISTINCT
            p.id AS paper_id,
            coalesce(p.name, p.title, p.id) AS title,
            toInteger(p.year) AS year,
            coalesce(toInteger(p.citation_count), 0) AS citations,
            p.pagerank AS pagerank
        ORDER BY citations DESC, title
    """, params)
except Exception as exc:
    st.error(f"Lỗi truy vấn phân tích giao thoa: {exc}")
    st.stop()

shared_authors = len(authors_df)
shared_papers = len(shared_papers_df)
independent_authors = int((authors_df["shared_papers"] == 0).sum()) if shared_authors else 0
overlapping_authors = int((authors_df["shared_papers"] > 0).sum()) if shared_authors else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Shared authors", f"{shared_authors:,}")
c2.metric("Shared papers", f"{shared_papers:,}")
c3.metric("Separate-paper authors", f"{independent_authors:,}", help="Tác giả có bài thuộc cả hai Topic nhưng không có Paper nào được gắn đồng thời cả hai.")
c4.metric("Shared-topic authors", f"{overlapping_authors:,}", help="Tác giả có ít nhất một Paper được gắn đồng thời cả hai Topic.")

st.info(
    "**Authors with separate papers:** có công trình thuộc cả hai Topic nhưng không có bài "
    "nào được gắn đồng thời cả hai. **Authors with shared-topic papers:** "
    "có ít nhất một bài báo gắn cả hai Topic."
)
st.divider()

st.subheader("Researchers across both topics")
if authors_df.empty:
    st.warning("Không tìm thấy tác giả có bài báo liên quan tới cả hai chủ đề.")
else:
    st.caption(
        "Danh sách xếp theo tổng lượt công trình ở hai Topic. Một Paper thuộc cả hai Topic "
        "được tính hai lượt. **k-core** và **Author PageRank** được tính trên mạng CO_AUTHOR."
    )
    author_columns = ["author", "papers_a", "papers_b", "shared_papers", "community", "degree", "k_core", "author_pagerank"]
    author_view = authors_df[author_columns].head(30).copy()
    author_view["author_pagerank"] = author_view["author_pagerank"].map(
        lambda v: f"{v:.6f}" if pd.notna(v) else "Chưa tính"
    )
    st.dataframe(author_view, hide_index=True, use_container_width=True)
    if authors_df["k_core"].isna().all():
        st.warning("Author.core_number chưa có trong Neo4j. Hãy kiểm tra bước ghi kết quả SNA.")

    st.subheader("Research communities")
    community_df = (
        authors_df.dropna(subset=["community"])
        .groupby("community")
        .size()
        .reset_index(name="shared_authors")
        .sort_values("shared_authors", ascending=False)
        .head(15)
        .copy()
    )
    if not community_df.empty:
        community_df["community_label"] = (
            "Community " + community_df["community"].astype(str)
        )
        fig = px.bar(
            community_df.sort_values("shared_authors"),
            x="shared_authors", y="community_label", orientation="h",
            text="shared_authors",
            labels={"shared_authors": "Number of shared researchers", "community_label": "Louvain community"},
            title="Top 15 communities by shared researchers",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=550, template="plotly_white", showlegend=False,
                          margin=dict(l=20, r=60, t=60, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Louvain phân nhóm theo quan hệ đồng tác giả, không phải theo Topic.")
    else:
        st.info("Chưa có community_id. Hãy kiểm tra dữ liệu Louvain trong Neo4j.")

st.subheader("Papers connecting both topics")
if not shared_papers_df.empty:
    paper_view = shared_papers_df[["title", "year", "citations", "pagerank"]].head(30).copy()
    paper_view["pagerank"] = paper_view["pagerank"].map(
        lambda v: f"{v:.6f}" if pd.notna(v) else "Chưa tính"
    )
    st.dataframe(paper_view, hide_index=True, use_container_width=True)
    st.caption(
        "Paper PageRank đo vị trí trên mạng trích dẫn CITES nội bộ; citation_count "
        "là số trích dẫn được lưu từ nguồn dữ liệu. Hai chỉ số không tương đương."
    )
    if shared_papers_df["pagerank"].isna().all():
        st.warning(
            "Paper.pagerank chưa được tính. Chạy compute_paper_pagerank.py từ bộ "
            "cập nhật Dashboard trước đó để bổ sung chỉ số."
        )
else:
    st.info("Không có bài báo được gắn đồng thời cả hai chủ đề.")

if not authors_df.empty:
    st.subheader("Researcher evidence explorer")
    author_options = dict(zip(authors_df["author_id"], authors_df["author"]))
    selected_author_id = st.selectbox(
        "Choose a researcher", list(author_options),
        format_func=lambda author_id: (
            f"{author_options[author_id]} | {str(author_id).rsplit('/', 1)[-1]}"
        ),
    )
    try:
        evidence_df = query_df("""
            MATCH (a:Author {id: $author_id})-[:AUTHORED]->(p:Paper)-[:HAS_TOPIC]->(t:Topic)
            WHERE t.id IN [$topic_a, $topic_b]
            RETURN DISTINCT
                p.id AS paper_id,
                coalesce(p.name, p.title, p.id) AS paper,
                toInteger(p.year) AS year,
                t.name AS topic,
                coalesce(toInteger(p.citation_count), 0) AS citations
            ORDER BY year DESC, paper
        """, {**params, "author_id": selected_author_id})
    except Exception as exc:
        st.error(f"Không thể tải bài báo bằng chứng: {exc}")
        evidence_df = pd.DataFrame()

    if not evidence_df.empty:
        st.dataframe(
            evidence_df[["paper", "year", "topic", "citations"]],
            hide_index=True, use_container_width=True,
        )
        st.caption("Bằng chứng: Author → AUTHORED → Paper → HAS_TOPIC → Topic.")
    else:
        st.info("Chưa có công trình làm bằng chứng cho tác giả được chọn.")

st.divider()
st.caption("Group 18 | Neo4j · Knowledge Graph · Social Network Analysis")
