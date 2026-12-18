
import os
from collections import defaultdict

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pyvis.network import Network

load_dotenv()

st.set_page_config(
    page_title="Bridge Researcher Explorer",
    page_icon="🌉",
    layout="wide"
)


@st.cache_resource
def get_driver():
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise ValueError("Missing NEO4J_PASSWORD")

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), password)
    )
    driver.verify_connectivity()
    return driver


@st.cache_data(ttl=300)
def query_df(cypher, params=None):
    with get_driver().session(
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    ) as session:
        return pd.DataFrame([
            dict(r) for r in session.run(cypher, params or {})
        ])


st.title("🌉 Bridge Researcher Explorer")
st.caption("Cross-community collaboration | Group 18")

st.write(
    "Khám phá các tác giả kết nối cộng đồng Louvain "
    "thông qua những công trình nghiên cứu chung."
)

# ==========================================
# 1. SELECT RESEARCH TOPICS
# ==========================================

topics = query_df("""
    MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
    RETURN t.topic_id AS id,
           t.name AS name,
           count(DISTINCT p) AS papers
    ORDER BY papers DESC
""")

if len(topics) < 2:
    st.error("Không đủ dữ liệu Topic.")
    st.stop()

topic_names = dict(zip(topics["id"], topics["name"]))
topic_ids = topics["id"].tolist()


def find_index(keyword, fallback):
    for i, tid in enumerate(topic_ids):
        if keyword.lower() in topic_names[tid].lower():
            return i
    return fallback


left, right = st.columns(2)

with left:
    topic_a = st.selectbox(
        "Topic A",
        topic_ids,
        index=find_index("Recommender Systems", 0),
        format_func=lambda x: topic_names[x]
    )

with right:
    topic_b = st.selectbox(
        "Topic B",
        topic_ids,
        index=find_index("Advanced Graph Neural", 1),
        format_func=lambda x: topic_names[x]
    )

if topic_a == topic_b:
    st.warning("Hãy chọn hai Topic khác nhau.")
    st.stop()

params = {"topic_a": topic_a, "topic_b": topic_b}

# ==========================================
# 2. FIND CROSS-COMMUNITY AUTHOR PAIRS
# ==========================================

try:
    pairs = query_df("""
        MATCH (a:Author)-[:CO_AUTHORED_WITH]-(b:Author)
        WHERE a.author_id < b.author_id
          AND a.community_id IS NOT NULL
          AND b.community_id IS NOT NULL
          AND a.community_id <> b.community_id
          AND (
            (
              EXISTS {
                MATCH (a)-[:AUTHORED]->(:Paper)
                      -[:HAS_TOPIC]->(ta:Topic)
                WHERE ta.topic_id = $topic_a
              }
              AND EXISTS {
                MATCH (b)-[:AUTHORED]->(:Paper)
                      -[:HAS_TOPIC]->(tb:Topic)
                WHERE tb.topic_id = $topic_b
              }
            )
            OR
            (
              EXISTS {
                MATCH (a)-[:AUTHORED]->(:Paper)
                      -[:HAS_TOPIC]->(tb:Topic)
                WHERE tb.topic_id = $topic_b
              }
              AND EXISTS {
                MATCH (b)-[:AUTHORED]->(:Paper)
                      -[:HAS_TOPIC]->(ta:Topic)
                WHERE ta.topic_id = $topic_a
              }
            )
          )

        MATCH (a)-[:AUTHORED]->(p:Paper)
              <-[:AUTHORED]-(b)

        WITH a, b,
             collect(DISTINCT {
                id: p.paper_id,
                title: p.title,
                year: p.year
             }) AS evidence

        RETURN
            a.author_id AS a_id,
            a.name AS a_name,
            a.community_id AS a_community,
            b.author_id AS b_id,
            b.name AS b_name,
            b.community_id AS b_community,
            evidence
    """, params)
except Exception as e:
    st.error(f"Neo4j query failed: {e}")
    st.stop()

if pairs.empty:
    st.info("Chưa tìm thấy liên kết phù hợp cho cặp Topic.")
    st.stop()

# Chuẩn hóa thứ tự community cho mọi cặp
pairs["community_a"] = pairs[
    ["a_community", "b_community"]
].min(axis=1)

pairs["community_b"] = pairs[
    ["a_community", "b_community"]
].max(axis=1)

# ==========================================
# 3. COMMUNITY CONNECTIONS
# ==========================================

community_rows = []

for (ca, cb), group in pairs.groupby(
    ["community_a", "community_b"]
):
    unique_papers = set()

    for evidence in group["evidence"]:
        for paper in evidence:
            if paper["id"] is not None:
                unique_papers.add(paper["id"])

    community_rows.append({
        "Community A": int(ca),
        "Community B": int(cb),
        "Author pairs": len(group),
        "Unique papers": len(unique_papers)
    })

community_df = pd.DataFrame(community_rows)
community_df = community_df.sort_values(
    ["Author pairs", "Unique papers"],
    ascending=False
)

st.subheader("Community connections")

c1, c2, c3 = st.columns(3)

c1.metric("Connected community pairs", len(community_df))
c2.metric("Cross-community author pairs", len(pairs))

all_papers = {
    p["id"]
    for evidence in pairs["evidence"]
    for p in evidence
    if p["id"] is not None
}
c3.metric("Unique evidence papers", len(all_papers))

st.dataframe(
    community_df.head(20),
    hide_index=True,
    use_container_width=True
)

# ==========================================
# 4. SELECT COMMUNITY PAIR
# ==========================================

st.divider()
st.subheader("Explore a community connection")

pair_options = [
    (int(row["Community A"]), int(row["Community B"]))
    for _, row in community_df.iterrows()
]

selected_pair = st.selectbox(
    "Select a community pair",
    pair_options,
    format_func=lambda x: f"Community {x[0]} ↔ {x[1]}"
)

ca, cb = selected_pair

selected = pairs[
    (pairs["community_a"] == ca)
    & (pairs["community_b"] == cb)
].copy()
# ==========================================
# 5. BRIDGE RESEARCHER RANKING
# ==========================================

researchers = {}

for _, row in selected.iterrows():
    for side, other in [("a", "b"), ("b", "a")]:
        author_id = row[f"{side}_id"]
        other_id = row[f"{other}_id"]

        if author_id not in researchers:
            researchers[author_id] = {
                "id": author_id,
                "name": row[f"{side}_name"] or author_id,
                "community": row[f"{side}_community"],
                "partners": set(),
                "papers": set()
            }

        researchers[author_id]["partners"].add(other_id)

        for paper in row["evidence"]:
            if paper["id"] is not None:
                researchers[author_id]["papers"].add(
                    paper["id"]
                )

ranking = pd.DataFrame([
    {
        "author_id": r["id"],
        "Author": r["name"],
        "Community": r["community"],
        "External partners": len(r["partners"]),
        "Unique papers": len(r["papers"])
    }
    for r in researchers.values()
])

ranking = ranking.sort_values(
    ["External partners", "Unique papers"],
    ascending=False
)

st.subheader("Bridge researchers")

st.caption(
    "Xếp hạng theo số đối tác đồng tác giả thuộc "
    "cộng đồng còn lại. Đây là chỉ số kết nối "
    "trong cặp cộng đồng đang chọn, không phải "
    "điểm ảnh hưởng học thuật tổng quát."
)

st.dataframe(
    ranking[[
        "Author", "Community",
        "External partners", "Unique papers"
    ]],
    hide_index=True,
    use_container_width=True
)

# ==========================================
# 6. INTERACTIVE NETWORK
# ==========================================

st.subheader("Cross-community network")

net = Network(
    height="520px",
    width="100%",
    bgcolor="#111827",
    font_color="#FFFFFF",
    cdn_resources="in_line"
)

for r in researchers.values():
    color = "#60A5FA" if r["community"] == ca \
        else "#F59E0B"

    net.add_node(
        r["id"],
        label=r["name"][:22],
        title=(
            f"{r['name']}\n"
            f"Community: {r['community']}\n"
            f"External partners: {len(r['partners'])}"
        ),
        color=color,
        size=16 + min(len(r["partners"]) * 3, 22)
    )

for _, row in selected.iterrows():
    net.add_edge(
        row["a_id"],
        row["b_id"],
        title=(
            "CO_AUTHORED_WITH | "
            f"{len(row['evidence'])} evidence papers"
        )
    )

net.barnes_hut(
    gravity=-3500,
    spring_length=170,
    spring_strength=0.025
)

components.html(
    net.generate_html(notebook=False),
    height=540
)

st.caption(
    "Màu xanh: Community A. "
    "Màu cam: Community B. "
    "Mỗi cạnh là một cặp đồng tác giả có "
    "công trình chung trong corpus."
)

# ==========================================
# 7. EXPLAIN RESEARCHER CONNECTIONS
# ==========================================

st.divider()
st.subheader("Evidence explorer")

name_map = dict(zip(
    ranking["author_id"],
    ranking["Author"]
))

chosen_author = st.selectbox(
    "Choose bridge researcher",
    ranking["author_id"].tolist(),
    format_func=lambda x: (
        f"{name_map[x]} | {x.rsplit('/', 1)[-1]}"
    )
)

evidence_rows = []

for _, row in selected.iterrows():
    if chosen_author not in [row["a_id"], row["b_id"]]:
        continue

    partner = (
        row["b_name"]
        if row["a_id"] == chosen_author
        else row["a_name"]
    )

    for paper in row["evidence"]:
        evidence_rows.append({
            "Partner": partner,
            "Paper": paper["title"],
            "Year": paper["year"],
            "Paper ID": paper["id"]
        })

if evidence_rows:
    evidence_df = pd.DataFrame(
        evidence_rows
    ).drop_duplicates()

    st.dataframe(
        evidence_df,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download evidence CSV",
        evidence_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="bridge_researcher_evidence.csv",
        mime="text/csv"
    )
else:
    st.info("Không tìm thấy bằng chứng.")

st.caption(
    "Results are limited to the existing corpus "
    "and cross-community co-authorship links "
    "matching the selected topics."
)
