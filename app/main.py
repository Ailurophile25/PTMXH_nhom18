"""Academic Research Explorer — Dashboard for the expanded Neo4j graph.

Replace app/main.py with this file. Requires the Paper PageRank patch to have
populated Paper.pagerank for the PageRank column to show numerical values.
"""
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

st.set_page_config(
    page_title="Academic Research Explorer",
    page_icon="🔬",
    layout="wide",
)


# ----------------------------------------
# 1. NEO4J CONNECTION
# ----------------------------------------
@st.cache_resource
def get_driver():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    if not password:
        raise ValueError("Chưa thiết lập NEO4J_PASSWORD trong .env")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


@st.cache_data(ttl=300)
def query_df(cypher, params=None):
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    with get_driver().session(database=database) as session:
        records = session.run(cypher, params or {})
        return pd.DataFrame([dict(r) for r in records])


# ----------------------------------------
# 2. PAGE HEADER
# ----------------------------------------
st.title("🔬 Academic Research Explorer")
st.caption("Research Trends & Knowledge Graph Analytics | Group 18")
st.markdown(
    "Khám phá xu hướng nghiên cứu, chủ đề và "
    "các công trình khoa học từ Neo4j Knowledge Graph."
)


# ----------------------------------------
# 3. LOAD FILTER OPTIONS
# ----------------------------------------
try:
    years_df = query_df("""
        MATCH (p:Paper)
        WHERE p.year IS NOT NULL
        RETURN DISTINCT toInteger(p.year) AS year
        ORDER BY year
    """)

    topics_df = query_df("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE t.id IS NOT NULL
        RETURN
            t.id AS topic_id,
            t.name AS topic,
            count(DISTINCT p) AS papers
        ORDER BY papers DESC, topic
    """)
except Exception as e:
    st.error(f"Không kết nối/truy vấn được Neo4j: {e}")
    st.stop()

if years_df.empty:
    st.error("Không tìm thấy Paper có năm công bố.")
    st.stop()

years = years_df["year"].dropna().astype(int).tolist()
if not years:
    st.error("Không tìm thấy năm công bố hợp lệ.")
    st.stop()

st.sidebar.header("Research filters")
selected_years = st.sidebar.slider(
    "Publication year",
    min_value=min(years),
    max_value=max(years),
    value=(min(years), max(years)),
)

topic_options = {"All topics": None}
for _, row in topics_df.iterrows():
    if pd.isna(row["topic_id"]) or pd.isna(row["topic"]):
        continue
    label = f"{row['topic']} ({int(row['papers'])})"
    topic_options[label] = row["topic_id"]

selected_label = st.sidebar.selectbox(
    "Research topic",
    options=list(topic_options.keys()),
)
topic_id = topic_options[selected_label]

params = {
    "start_year": selected_years[0],
    "end_year": selected_years[1],
    "topic_id": topic_id,
}

topic_filter = """
    AND (
        $topic_id IS NULL
        OR EXISTS {
            MATCH (p)-[:HAS_TOPIC]->(selected_topic:Topic)
            WHERE selected_topic.id = $topic_id
        }
    )
"""


# ----------------------------------------
# 4. SUMMARY AND PUBLICATION TREND
# ----------------------------------------
try:
    papers_df = query_df(
        """
        MATCH (p:Paper)
        WHERE toInteger(p.year) >= $start_year
          AND toInteger(p.year) <= $end_year
        """ + topic_filter + """
        RETURN toInteger(p.year) AS year,
               count(p) AS paper_count
        ORDER BY year
        """,
        params,
    )

    total_authors_df = query_df(
        """
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
        WHERE toInteger(p.year) >= $start_year
          AND toInteger(p.year) <= $end_year
        """ + topic_filter + """
        RETURN count(DISTINCT a) AS total
        """,
        params,
    )
except Exception as e:
    st.error(f"Không tải được thống kê tổng quan: {e}")
    st.stop()

total_papers = int(papers_df["paper_count"].sum()) if not papers_df.empty else 0
total_authors = int(total_authors_df.iloc[0]["total"]) if not total_authors_df.empty else 0

c1, c2, c3 = st.columns(3)
c1.metric("Papers", f"{total_papers:,}")
c2.metric("Authors", f"{total_authors:,}")
c3.metric("Year range", f"{selected_years[0]}–{selected_years[1]}")

st.divider()
st.subheader("Publication trends")
if not papers_df.empty:
    if selected_years[0] == selected_years[1]:
        # A single year is a count, not a multi-year trend. Avoid fake adjacent years
        # and fractional tick labels for an integer number of publications.
        one_year = int(selected_years[0])
        fig = px.bar(
            papers_df, x="year", y="paper_count", text="paper_count",
            labels={"year": "Publication year", "paper_count": "Number of papers"},
        )
        fig.update_xaxes(tickmode="array", tickvals=[one_year], ticktext=[str(one_year)],
                         range=[one_year - 0.5, one_year + 0.5])
        fig.update_yaxes(tickformat=",d", rangemode="tozero")
        fig.update_traces(textposition="outside")
        st.caption(f"Thống kê riêng năm {one_year}; không suy ra xu hướng nhiều năm.")
    else:
        fig = px.line(
            papers_df,
            x="year", y="paper_count", markers=True,
            labels={"year": "Publication year", "paper_count": "Number of papers"},
        )
        fig.update_xaxes(dtick=1, range=[selected_years[0], selected_years[1]])
        fig.update_yaxes(tickformat=",d", rangemode="tozero")
    fig.update_layout(template="plotly_white", height=400)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Không có công trình phù hợp với bộ lọc.")


# ----------------------------------------
# 5. TOP RESEARCH TOPICS
# ----------------------------------------
st.subheader("Top research topics")
try:
    top_topics_df = query_df(
        """
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE toInteger(p.year) >= $start_year
          AND toInteger(p.year) <= $end_year
        """ + topic_filter + """
        RETURN t.name AS topic,
               count(DISTINCT p) AS paper_count
        ORDER BY paper_count DESC
        LIMIT 15
        """,
        params,
    )
except Exception as e:
    st.error(f"Không tải được chủ đề nghiên cứu: {e}")
    st.stop()

if not top_topics_df.empty:
    fig_topics = px.bar(
        top_topics_df.sort_values("paper_count"),
        x="paper_count", y="topic", orientation="h",
        labels={"paper_count": "Number of papers", "topic": "Research topic"},
    )
    fig_topics.update_layout(template="plotly_white", height=520)
    st.plotly_chart(fig_topics, use_container_width=True)
else:
    st.info("Không có chủ đề phù hợp với bộ lọc.")

st.caption(
    "Một Paper có thể liên kết với nhiều Topic. "
    "Vì vậy tổng số lượt gắn chủ đề có thể lớn hơn tổng số Paper."
)


# ----------------------------------------
# 6. MOST CITED PAPERS — NEW GRAPH SCHEMA
# ----------------------------------------
st.subheader("Most cited papers")

try:
    top_papers_df = query_df(
        """
        MATCH (p:Paper)
        WHERE toInteger(p.year) >= $start_year
          AND toInteger(p.year) <= $end_year
        """ + topic_filter + """
        WITH p
        ORDER BY coalesce(toInteger(p.citation_count), 0) DESC,
                 coalesce(p.name, p.title)
        LIMIT 20
        OPTIONAL MATCH (p)-[:HAS_TOPIC]->(t:Topic)
        WITH p, [topic_name IN collect(DISTINCT t.name)
                 WHERE topic_name IS NOT NULL] AS topic_names
        RETURN
            coalesce(p.name, p.title, p.id) AS title,
            toInteger(p.year) AS year,
            coalesce(toInteger(p.citation_count), 0) AS citations,
            p.pagerank AS pagerank,
            topic_names AS topics
        ORDER BY citations DESC, title
        """,
        params,
    )
except Exception as e:
    st.error(f"Không tải được bảng bài báo trích dẫn nhiều nhất: {e}")
    st.stop()

if not top_papers_df.empty:
    top_papers_df["topics"] = top_papers_df["topics"].apply(
        lambda values: ", ".join(values) if isinstance(values, list) else ""
    )
    st.dataframe(
        top_papers_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Paper"),
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "citations": st.column_config.NumberColumn("Citations", format="%d"),
            "pagerank": st.column_config.NumberColumn("Paper PageRank", format="%.7f"),
            "topics": st.column_config.TextColumn("Assigned topics"),
        },
    )
    if top_papers_df["pagerank"].isna().all():
        st.info(
            "PageRank của Paper chưa có trong Neo4j. "
            "Chạy compute_paper_pagerank.py để tính trên mạng CITES."
        )
else:
    st.info("Không có bài báo phù hợp với bộ lọc.")

st.caption(
    "Citations là số lượt trích dẫn được lưu từ nguồn dữ liệu; "
    "Paper PageRank được tính trên các cạnh CITES trong tập Paper hiện tại. "
    "Assigned topics được lấy từ quan hệ HAS_TOPIC."
)

st.divider()
st.caption("Group 18 | Neo4j · NLP · Network Analysis")
