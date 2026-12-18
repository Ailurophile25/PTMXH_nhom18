"""Multi-hop researcher explorer for the December 2026 academic Neo4j dataset.

Schema: (:Author {id,name})-[:CO_AUTHOR]->(:Author),
        (:Author)-[:AUTHORED]->(:Paper {id,name,year}).
"""
import os
from collections import deque

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from neo4j import GraphDatabase, Query
from pyvis.network import Network

load_dotenv()

st.set_page_config(page_title="Multi-hop Research Explorer", page_icon="🔗", layout="wide")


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


def run_query(cypher, params=None, timeout_seconds=None):
    with get_driver().session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
        statement = Query(cypher, timeout=timeout_seconds) if timeout_seconds else cypher
        return [dict(record) for record in session.run(statement, params or {})]


st.title("🔗 Multi-hop Research Connection Finder")
st.caption("Explore collaboration paths between researchers | Group 18")
st.markdown(
    "Chọn hai nhà nghiên cứu để tìm đường cộng tác ngắn nhất, "
    "xem tác giả trung gian và bài báo chứng minh từng quan hệ."
)

# The new corpus has Author.id and CO_AUTHOR; it does not require component_id,
# author_id, collaboration_degree, or community_id from the old graph.
try:
    authors = run_query("""
        MATCH (a:Author)-[:CO_AUTHOR]-(b:Author)
        WHERE a.id IS NOT NULL AND a.name IS NOT NULL
        WITH a, count(DISTINCT b) AS degree
        RETURN a.id AS id, a.name AS name, degree,
               a.community_id AS community
        ORDER BY name, id
    """)
except Exception as exc:
    st.error(f"Cannot load researchers from Neo4j: {exc}")
    st.stop()

if len(authors) < 2:
    st.error(
        "Không có đủ tác giả có quan hệ CO_AUTHOR trong Neo4j. "
        "Hãy kiểm tra database và các cạnh CO_AUTHOR."
    )
    st.stop()

author_map = {a["id"]: a for a in authors}
author_ids = list(author_map)


def author_label(author_id):
    author = author_map[author_id]
    short_id = str(author_id).rsplit("/", 1)[-1]
    return f"{author['name']} | {short_id}"


st.caption(f"Đã tìm thấy {len(author_ids):,} tác giả có ít nhất một cạnh đồng tác giả.")

# Build an in-memory, undirected adjacency list once for fast, reliable
# researcher B filtering. This uses the actual CO_AUTHOR network, not old
# community_id/component_id values, and does not alter the Neo4j database.
@st.cache_data(ttl=3600, show_spinner="Đang tải mạng đồng tác giả để lọc kết nối…")
def get_collaboration_adjacency():
    edge_rows = run_query("""
        MATCH (a:Author)-[:CO_AUTHOR]-(b:Author)
        WHERE a.id IS NOT NULL AND b.id IS NOT NULL AND a.id <> b.id
        RETURN DISTINCT a.id AS source, b.id AS target
    """)
    neighbor_sets = {}
    for edge in edge_rows:
        a_id, b_id = edge["source"], edge["target"]
        neighbor_sets.setdefault(a_id, set()).add(b_id)
        neighbor_sets.setdefault(b_id, set()).add(a_id)
    return {node_id: tuple(neighbors) for node_id, neighbors in neighbor_sets.items()}


def reachable_distances(adjacency, source, hop_limit=None):
    """Breadth-first search: shortest collaboration distance from source."""
    distances = {source: 0}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        distance = distances[current]
        if hop_limit is not None and distance >= hop_limit:
            continue
        for neighbor in adjacency.get(current, ()):
            if neighbor not in distances:
                distances[neighbor] = distance + 1
                queue.append(neighbor)
    return distances


try:
    adjacency = get_collaboration_adjacency()
except Exception as exc:
    st.error(f"Không thể tải mạng CO_AUTHOR để lọc tác giả: {exc}")
    st.stop()

st.subheader("Choose researchers")
st.caption("Chỉ hiển thị các cặp tác giả có đường cộng tác ngắn nhất không quá 13 bước.")

col_a, col_b = st.columns(2)
with col_a:
    source_id = st.selectbox(
        "Researcher A", author_ids, index=0,
        format_func=author_label, key="multi_source",
    )

# Breadth-first search trên CO_AUTHOR: chỉ giữ tác giả có thể tới trong <= 13 bước.
distances = reachable_distances(adjacency, source_id, hop_limit=13)
reachable_ids = [
    author_id for author_id in author_ids
    if author_id != source_id and author_id in distances
]
# Ưu tiên các đường ngắn nhất để dễ demo, vẫn giữ toàn bộ kết quả <= 13 bước.
reachable_ids.sort(key=lambda author_id: (distances[author_id], author_map[author_id]["name"].casefold()))

with col_b:
    if reachable_ids:
        target_id = st.selectbox(
            "Researcher B (có kết nối trong 13 bước)",
            reachable_ids,
            index=0,
            format_func=lambda author_id: (
                f"{author_label(author_id)} · {distances[author_id]} bước"
            ),
            key="multi_filtered_target",
        )
    else:
        target_id = None
        st.warning("Không có tác giả khác kết nối trong tối đa 13 bước.")

st.caption(
    f"Tìm thấy {len(reachable_ids):,} tác giả có đường kết nối tối đa 13 bước "
    "với Researcher A (theo mạng CO_AUTHOR)."
)

submitted = st.button(
    "🔎 Find research connection", type="primary", use_container_width=True
)

if not submitted:
    st.info("Chọn hai tác giả khác nhau rồi nhấn 'Find research connection'.")
    st.stop()

if target_id is None:
    st.warning("Không có Researcher B phù hợp với phạm vi đang chọn.")
    st.stop()

if source_id == target_id:
    st.warning("Hãy chọn hai tác giả khác nhau.")
    st.stop()

cypher_path = """
    MATCH (a:Author {id: $source_id})
    MATCH (b:Author {id: $target_id})
    MATCH path = shortestPath((a)-[:CO_AUTHOR*..13]-(b))
    RETURN length(path) AS hops,
           [n IN nodes(path) | {
               id: n.id,
               name: coalesce(n.name, n.id),
               community: n.community_id
           }] AS authors
"""
try:
    with st.spinner("Đang tìm đường cộng tác tối đa 13 bước…"):
        results = run_query(
            cypher_path,
            {"source_id": source_id, "target_id": target_id},
            timeout_seconds=25,
        )
except Exception as exc:
    error_message = str(exc)
    if any(word in error_message.lower() for word in ("timeout", "timed out", "terminated")):
        st.warning(
            "Truy vấn quá thời gian 25 giây. Chưa thể xác minh đường đi; "
            "hãy thử cặp tác giả khác."
        )
    else:
        st.error(f"Shortest path query failed: {exc}")
    st.stop()

if not results:
    st.warning(
        "Danh sách lọc dự đoán có đường kết nối trong 13 bước, nhưng Neo4j "
        "không trả về đường đi. Hãy tải lại trang để cập nhật cache mạng đồng tác giả."
    )
    st.stop()

path = results[0]
path_authors = path["authors"]
hops = path["hops"]

# Get actual collaboration degree for each researcher on the selected path.
try:
    degree_rows = run_query("""
        UNWIND $ids AS author_id
        MATCH (a:Author {id: author_id})
        OPTIONAL MATCH (a)-[:CO_AUTHOR]-(b:Author)
        RETURN a.id AS id, count(DISTINCT b) AS degree
    """, {"ids": [author["id"] for author in path_authors]})
    degrees = {item["id"]: item["degree"] for item in degree_rows}
except Exception:
    degrees = {}
for author in path_authors:
    author["degree"] = degrees.get(author["id"])

st.divider()
c1, c2, c3 = st.columns(3)
c1.metric("Shortest path", f"{hops} hops")
c2.metric("Researchers on path", len(path_authors))
c3.metric("Intermediate researchers", max(0, len(path_authors) - 2))

if hops == 1:
    st.success("Hai tác giả có quan hệ đồng tác giả trực tiếp.")
else:
    st.success(f"Tìm thấy đường kết nối qua {hops - 1} tác giả trung gian.")

st.subheader("Research collaboration path")
net = Network(
    height="430px", width="100%", directed=False,
    bgcolor="#111827", font_color="#FFFFFF", cdn_resources="in_line"
)
for i, author in enumerate(path_authors):
    endpoint = i in (0, len(path_authors) - 1)
    community = author["community"] if author["community"] is not None else "Not calculated"
    net.add_node(
        author["id"],
        label=str(author["name"])[:26],
        title=(f"Author: {author['name']}\n"
               f"Collaboration degree: {author['degree']}\n"
               f"Community: {community}"),
        color="#38BDF8" if endpoint else "#F59E0B",
        size=35 if endpoint else 25,
    )
for i in range(hops):
    net.add_edge(
        path_authors[i]["id"], path_authors[i + 1]["id"],
        title="CO_AUTHOR (undirected collaboration)", width=3,
    )
net.set_options("""
{
  "physics": {"enabled": false},
  "layout": {"hierarchical": {
    "enabled": true, "direction": "LR",
    "sortMethod": "directed", "nodeSpacing": 180,
    "levelSeparation": 230
  }},
  "edges": {"smooth": false, "color": {"color": "#94A3B8"}},
  "interaction": {"hover": true, "dragNodes": true, "zoomView": true}
}
""")
components.html(net.generate_html(notebook=False), height=450, scrolling=False)

st.subheader("Step-by-step reasoning")
path_rows = []
for i, author in enumerate(path_authors):
    role = "Source" if i == 0 else "Target" if i == hops else "Intermediate"
    path_rows.append({
        "Step": i, "Researcher": author["name"], "Role": role,
        "Community": author["community"] if author["community"] is not None else "Not calculated",
        "Degree": author["degree"],
    })
st.dataframe(pd.DataFrame(path_rows), hide_index=True, use_container_width=True)

st.subheader("Evidence: Shared publications")
all_evidence = []
for i in range(hops):
    a, b = path_authors[i], path_authors[i + 1]
    try:
        papers = run_query("""
            MATCH (a:Author {id: $id_a})-[:AUTHORED]->(p:Paper)
                  <-[:AUTHORED]-(b:Author {id: $id_b})
            RETURN DISTINCT p.id AS paper_id,
                   coalesce(p.name, p.title, p.id) AS title,
                   p.year AS year
            ORDER BY year DESC, title
            LIMIT 5
        """, {"id_a": a["id"], "id_b": b["id"]})
    except Exception as exc:
        st.error(f"Could not load paper evidence at hop {i + 1}: {exc}")
        papers = []

    with st.expander(f"Hop {i + 1}: {a['name']} ↔ {b['name']}", expanded=(i == 0)):
        if papers:
            st.write(f"Đã xác minh {len(papers)} bài báo chung (hiển thị tối đa 5).")
            df = pd.DataFrame(papers)
            st.dataframe(df[["title", "year"]], hide_index=True, use_container_width=True)
            for paper in papers:
                if str(paper["paper_id"]).startswith("http"):
                    st.markdown(f"- [{paper['title']}]({paper['paper_id']})")
        else:
            st.warning(
                "Có cạnh CO_AUTHOR nhưng không tìm được Paper chung qua AUTHORED. "
                "Cạnh cộng tác tồn tại, nhưng chưa có bằng chứng bài báo trong truy vấn này."
            )

    for paper in papers:
        all_evidence.append({
            "Hop": i + 1, "Author A": a["name"], "Author B": b["name"],
            "Paper": paper["title"], "Year": paper["year"],
            "Paper ID": paper["paper_id"],
        })

st.divider()
if all_evidence:
    evidence_df = pd.DataFrame(all_evidence)
    st.download_button(
        "📥 Export path evidence (CSV)",
        data=evidence_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="research_path_evidence.csv",
        mime="text/csv",
    )

st.caption(
    "Shortest path is calculated on unweighted CO_AUTHOR relationships "
    "(maximum 13 hops). A hop indicates co-authorship, not citation or "
    "personal acquaintance. Community IDs are sourced from the current Neo4j database."
)
