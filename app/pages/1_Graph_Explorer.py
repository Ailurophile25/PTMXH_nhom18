
import os
from collections import Counter

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dotenv import load_dotenv
from neo4j import GraphDatabase
from pyvis.network import Network

load_dotenv()

st.set_page_config(
    page_title="Knowledge Graph Explorer",
    page_icon="🕸️",
    layout="wide",
)

# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

@st.cache_resource
def get_driver():
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(
            os.getenv("NEO4J_USER", "neo4j"),
            os.getenv("NEO4J_PASSWORD"),
        ),
    )
    driver.verify_connectivity()
    return driver


def run_query(query, params=None):
    with get_driver().session(
        database=os.getenv("NEO4J_DATABASE", "neo4j")
    ) as session:
        return [
            dict(record)
            for record in session.run(query, params or {})
        ]


# ==========================================
# 2. PAGE HEADER
# ==========================================

st.title("🕸️ Knowledge Graph Explorer")

st.caption(
    "Explore academic relationships using "
    "Neo4j Knowledge Graph | Group 18"
)

st.markdown(
    "Tìm kiếm một bài báo và khám phá tác giả, "
    "chủ đề, tổ chức và các công trình trích dẫn."
)

# ==========================================
# 3. PAPER SEARCH
# ==========================================

search_text = st.text_input(
    "🔎 Search research papers",
    placeholder="Nhập tên bài báo, ví dụ: Netflix",
)

if not search_text.strip():
    st.info("Nhập một từ khóa để tìm bài báo.")
    st.stop()

try:
    papers = run_query(
        """
        MATCH (p:Paper)
        WHERE toLower(coalesce(p.title, ""))
              CONTAINS toLower($keyword)
        RETURN
            p.paper_id AS paper_id,
            p.title AS title,
            p.year AS year,
            p.citation_count AS citations
        ORDER BY citations DESC, title
        LIMIT 30
        """,
        {"keyword": search_text.strip()},
    )
except Exception as e:
    st.error(f"Lỗi truy vấn Neo4j: {e}")
    st.stop()

if not papers:
    st.warning("Không tìm thấy bài báo phù hợp.")
    st.stop()

paper_options = {
    f"{p['title']} ({p['year']}) "
    f"[{i + 1}]": p
    for i, p in enumerate(papers)
}

selected_label = st.selectbox(
    "Select a paper",
    options=list(paper_options.keys()),
)

selected_paper = paper_options[selected_label]
paper_id = selected_paper["paper_id"]

st.divider()

st.subheader(selected_paper["title"])

c1, c2 = st.columns(2)
c1.metric("Publication year", selected_paper["year"])
c2.metric(
    "Citation count",
    selected_paper["citations"] or 0,
)

# ==========================================
# 4. GRAPH DATA COLLECTION
# ==========================================

nodes = {}
edges = set()

COLORS = {
    "Paper": "#6186DC",
    "Author": "#E4A366",
    "Topic": "#49B5A5",
    "Institution": "#AD8BDC",
}

def add_node(kind, raw_id, label):
    if raw_id is None:
        return None

    node_id = f"{kind}:{raw_id}"

    if node_id not in nodes:
        nodes[node_id] = {
            "label": str(label or raw_id),
            "kind": kind,
        }

    return node_id


def add_edge(
    source_kind, source_id, source_label,
    target_kind, target_id, target_label,
    relationship,
):
    source = add_node(
        source_kind, source_id, source_label
    )
    target = add_node(
        target_kind, target_id, target_label
    )

    if source and target:
        edges.add((source, target, relationship))


add_node(
    "Paper",
    paper_id,
    selected_paper["title"],
)

try:
    # Paper -> Topic
    topics = run_query(
        """
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE p.paper_id = $paper_id
        RETURN DISTINCT
            t.topic_id AS id,
            t.name AS name
        LIMIT 20
        """,
        {"paper_id": paper_id},
    )

    for t in topics:
        add_edge(
            "Paper", paper_id, selected_paper["title"],
            "Topic", t["id"], t["name"],
            "HAS_TOPIC",
        )

    # Author -> Paper
    authors = run_query(
        """
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
        WHERE p.paper_id = $paper_id
        RETURN DISTINCT
            a.author_id AS id,
            a.name AS name
        LIMIT 30
        """,
        {"paper_id": paper_id},
    )

    for a in authors:
        add_edge(
            "Author", a["id"], a["name"],
            "Paper", paper_id, selected_paper["title"],
            "AUTHORED",
        )

    # Author -> Institution (2-hop expansion)
    author_ids = [
        a["id"] for a in authors
        if a["id"] is not None
    ]

    affiliations = run_query(
        """
        MATCH (a:Author)-[:AFFILIATED_WITH]->(i:Institution)
        WHERE a.author_id IN $author_ids
        RETURN DISTINCT
            a.author_id AS author_id,
            a.name AS author_name,
            i.institution_id AS institution_id,
            i.name AS institution_name
        LIMIT 40
        """,
        {"author_ids": author_ids},
    )

    for r in affiliations:
        add_edge(
            "Author",
            r["author_id"],
            r["author_name"],
            "Institution",
            r["institution_id"],
            r["institution_name"],
            "AFFILIATED_WITH",
        )

    # Paper -> cited Paper
    cited_papers = run_query(
        """
        MATCH (p:Paper)-[:CITES]->(q:Paper)
        WHERE p.paper_id = $paper_id
        RETURN DISTINCT
            q.paper_id AS id,
            q.title AS title
        LIMIT 15
        """,
        {"paper_id": paper_id},
    )

    for p in cited_papers:
        add_edge(
            "Paper", paper_id, selected_paper["title"],
            "Paper", p["id"], p["title"],
            "CITES",
        )

    # Citing Paper -> selected Paper
    citing_papers = run_query(
        """
        MATCH (q:Paper)-[:CITES]->(p:Paper)
        WHERE p.paper_id = $paper_id
        RETURN DISTINCT
            q.paper_id AS id,
            q.title AS title
        LIMIT 15
        """,
        {"paper_id": paper_id},
    )

    for p in citing_papers:
        add_edge(
            "Paper", p["id"], p["title"],
            "Paper", paper_id, selected_paper["title"],
            "CITES",
        )

except Exception as e:
    st.error(f"Lỗi lấy dữ liệu đồ thị: {e}")
    st.stop()

# ==========================================
# 5. SUMMARY
# ==========================================

counts = Counter(
    node["kind"] for node in nodes.values()
)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Nodes", len(nodes))
c2.metric("Edges", len(edges))
c3.metric("Papers", counts["Paper"])
c4.metric("Authors", counts["Author"])
c5.metric("Topics", counts["Topic"])

# ==========================================
# 6. INTERACTIVE GRAPH
# ==========================================

st.subheader("Interactive Knowledge Graph")

net = Network(
    height="580px",
    width="100%",
    bgcolor="#111827",
    font_color="#FFFFFF",
    directed=True,
    cdn_resources="in_line",
)

for node_id, node in nodes.items():
    kind = node["kind"]
    label = node["label"]

    is_selected = (
        node_id == f"Paper:{paper_id}"
    )

    net.add_node(
        node_id,
        label=(
            label[:35] + "..."
            if len(label) > 35
            else label
        ),
        title=f"{kind}: {label}",
        color=COLORS[kind],
        size=32 if is_selected else 18,
    )

for source, target, relationship in sorted(edges):
    net.add_edge(
        source,
        target,
        title=relationship,
        arrows="to",
    )

net.barnes_hut(
    gravity=-3500,
    central_gravity=0.25,
    spring_length=170,
    spring_strength=0.025,
    damping=0.85,
)

html = net.generate_html(notebook=False)

components.html(
    html,
    height=600,
    scrolling=False,
)

st.caption(
    "Kéo các nút để thay đổi bố cục. "
    "Di chuột để xem tên đầy đủ và loại quan hệ."
)

# ==========================================
# 7. EVIDENCE TABLES
# ==========================================

st.divider()

st.subheader("Graph evidence")

tab1, tab2, tab3 = st.tabs([
    "Authors",
    "Topics",
    "Citations",
])

with tab1:
    if authors:
        st.dataframe(
            pd.DataFrame(authors),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Không có dữ liệu tác giả.")

with tab2:
    if topics:
        st.dataframe(
            pd.DataFrame(topics),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Không có dữ liệu chủ đề.")

with tab3:
    st.markdown("**Papers cited by selected paper**")
    if cited_papers:
        st.dataframe(
            pd.DataFrame(cited_papers),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Không có trích dẫn nội bộ.")

    st.markdown("**Papers citing selected paper**")
    if citing_papers:
        st.dataframe(
            pd.DataFrame(citing_papers),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Không có bài báo trích dẫn trong corpus.")

st.caption(
    "Graph Explorer V1 | "
    "Limited neighborhood visualization. "
    "Not the full knowledge graph."
)
