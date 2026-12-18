"""GraphRAG final candidate: verified relational answers + semantic summaries.
Back up the existing Streamlit page before replacing it.
"""
import json
import os
import re
import unicodedata
from collections import defaultdict

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase, unit_of_work

load_dotenv()
st.set_page_config(page_title="GraphRAG Research Assistant", page_icon="🧭", layout="wide")

MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
VECTOR_INDEX = "paper_embedding_index"  # Static trusted index identifier
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def norm(value):
    value = unicodedata.normalize("NFKD", str(value or "").replace("đ", "d").replace("Đ", "D"))
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", value.lower()).strip()


def mentions(text, phrase):
    phrase = norm(phrase)
    if len(phrase) < 5:
        return False
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", norm(text)) is not None


@st.cache_resource
def driver():
    pwd = os.getenv("NEO4J_PASSWORD")
    if not pwd:
        raise RuntimeError("NEO4J_PASSWORD chưa được cấu hình trong .env")
    d = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), pwd),
    )
    d.verify_connectivity()
    return d


@unit_of_work(timeout=30)
def _read_tx(tx, cypher, params):
    return [r.data() for r in tx.run(cypher, params)]


def query(cypher, params=None):
    """Bounded read transaction; consume results before session closes."""
    with driver().session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
        return session.execute_read(_read_tx, cypher, params or {})


@st.cache_data(ttl=600)
def catalog():
    topics = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE t.topic_id IS NOT NULL AND t.name IS NOT NULL
        RETURN t.topic_id AS id, t.name AS name, count(DISTINCT p) AS count
        ORDER BY count DESC, name
    """)
    authors = query("""
        MATCH (a:Author)
        WHERE a.author_id IS NOT NULL AND a.name IS NOT NULL
        RETURN a.author_id AS id, a.name AS name
        ORDER BY name, id
    """)
    return topics, authors


def extract_quoted_titles(text):
    """Pair quote delimiters: apostrophes inside double quotes are preserved."""
    titles = []
    pattern = r'"([^"\n]{8,300})"|“([^”\n]{8,300})”|‘([^’\n]{8,300})’|\'([^\'\n]{8,300})\''
    for match in re.finditer(pattern, text):
        titles.append(next(v for v in match.groups() if v is not None).strip())
    return titles


def without_quoted_titles(text):
    for title in extract_quoted_titles(text):
        text = text.replace(title, ' ')
    return text


def find_names(text, entries, max_results=4):
    """Return matching ID records, keeping homonyms instead of silently choosing one."""
    found = [x for x in entries if mentions(text, x['name'])]
    found.sort(key=lambda x: (-len(norm(x['name'])), x['name'], x['id']))
    result = []
    for x in found:
        # Drop short-name substring collisions, but keep identical names with different IDs.
        if not any(norm(x['name']) != norm(y['name']) and
                   norm(x['name']) in norm(y['name']) for y in result):
            result.append(x)
    return result[:max_results]


def year_limits(question):
    """Parse explicit bounded years and year-specific paper requests."""
    q = norm(without_quoted_titles(question))
    span = re.search(r'(?:from|between|tu|giai doan)\s+(20\d{2}|19\d{2})\s+(?:to|and|den|va|[-–])\s+(20\d{2}|19\d{2})', q)
    if not span:
        span = re.search(r'\b(20\d{2}|19\d{2})\s*[-–]\s*(20\d{2}|19\d{2})\b', q)
    if span:
        a, b = int(span[1]), int(span[2])
        return min(a,b), max(a,b)
    years = re.findall(r'(?<!\d)(?:19|20)\d{2}(?!\d)', q)
    if len(years) == 1:
        y = int(years[0]); return y, y
    return None, None


def is_direct_paper_citation_question(question):
    """Route a named Paper A -> Paper B citation check before semantic search.

    Quoted titles are treated as requested entities, never vector candidates.
    Also supports Vietnamese questions such as 'Bài A có trích dẫn bài B không?'.
    """
    if len(extract_quoted_titles(question)) < 2:
        return False
    q = norm(without_quoted_titles(question))
    return bool(re.search(r"\bcit(?:e|es|ed|ing|ation|ations)\b", q)
                or 'trich dan' in q or 'tham khao' in q)


def route(question, topics, authors):
    # Direct citation takes priority even if the titles contain 'community',
    # 'graph', 'trend', or other terms that would trigger semantic retrieval.
    if is_direct_paper_citation_question(question):
        return 'paper_citation', [], []
    q = norm(without_quoted_titles(question))
    selected_topics = find_names(question, topics)
    selected_authors = find_names(question, authors, max_results=20)
    if re.search(r'\b(?:what|which) papers did .+ publish in (?:19|20)\d{2}', q) or re.search(r'\b(?:bai bao|cong trinh).+\b(?:tac gia|cua).+\b(?:19|20)\d{2}', q):
        return 'author_year', selected_topics, selected_authors
    # Exact paper-author questions always go through entity lookup, regardless of
    # terms such as "trends", "connected" in the quoted publication title.
    if semantic_intent(question) == 'authors' and (extract_quoted_titles(question) or re.search(r'https?://openalex\.org/W\d+',question,re.I)):
        return 'semantic', selected_topics, selected_authors
    bridge_terms = ('louvain','cross-community','cross community','between communities',
                    'different communities','bridge researcher','cong dong khac nhau',
                    'lien cong dong','cau noi cong dong','giua cac cong dong',
                    'hop tac xuyen cong dong')
    if any(x in q for x in bridge_terms):
        return 'community_bridge', selected_topics, selected_authors
    trend_terms = ('xu huong','theo nam','qua cac nam','trend','over time',
                   'publication by year','growth of publications','timeline','each year',
                   'per year','by year','yearly','annual publications','hang nam','moi nam')
    compare_terms = ('giao thoa','giao nhau','so sanh hai chu de','giua hai chu de',
                     'both topics','between topics','intersection','cross-topic',
                     'compare','overlap between','shared authors between','so sanh')
    trend = any(x in q for x in trend_terms)
    compare = any(x in q for x in compare_terms)
    if trend and compare and len({x['id'] for x in selected_topics}) >= 2:
        return 'compare_trends', selected_topics, selected_authors
    path_terms = ('duong di','duong cong tac','ket noi hai tac gia','shortest path',
                  'shortest co-authorship path','co-authorship path','coauthor path',
                  'co-author path','collaboration path','lien he giua hai tac gia')
    path = any(x in q for x in path_terms)
    if path and (len(selected_authors)>=2 or 'author' in q or 'tac gia' in q or 'researcher' in q):
        return 'author_path', selected_topics, selected_authors
    if trend:
        return 'trend', selected_topics, selected_authors
    if compare:
        return 'cross_topic', selected_topics, selected_authors
    return 'semantic', selected_topics, selected_authors

CROSS_TOPIC_CYPHER = """
MATCH (a:Author)-[:AUTHORED]->(p:Paper)-[:HAS_TOPIC]->(t:Topic)
WHERE t.topic_id IN [$topic_a, $topic_b]
WITH a,
     collect(DISTINCT CASE WHEN t.topic_id=$topic_a THEN p.paper_id END) AS pa,
     collect(DISTINCT CASE WHEN t.topic_id=$topic_b THEN p.paper_id END) AS pb
WHERE size(pa)>0 AND size(pb)>0
RETURN a.author_id AS author_id, a.name AS name,
       a.community_id AS community_id,
       size(pa) AS papers_a, size(pb) AS papers_b,
       size([pid IN pa WHERE pid IN pb]) AS shared_papers
ORDER BY papers_a + papers_b DESC, name
"""


def cross_topic(t1, t2):
    params = {"topic_a": t1["id"], "topic_b": t2["id"]}
    authors = query(CROSS_TOPIC_CYPHER, params)
    overlap = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(:Topic {topic_id:$topic_a})
        MATCH (p)-[:HAS_TOPIC]->(:Topic {topic_id:$topic_b})
        RETURN count(DISTINCT p) AS shared_papers
    """, params)[0]["shared_papers"]
    examples = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(:Topic {topic_id:$topic_a})
        MATCH (p)-[:HAS_TOPIC]->(:Topic {topic_id:$topic_b})
        RETURN DISTINCT p.paper_id AS paper_id, p.title AS title,
               p.year AS year, p.citation_count AS citations
        ORDER BY citations DESC, title LIMIT 5
    """, params)
    return {
        "type": "cross_topic", "topics": [t1["name"], t2["name"]],
        "shared_author_count": len(authors), "shared_paper_count": overlap,
        "top_shared_authors": authors[:10], "example_shared_papers": examples,
        "query_path": "Topic <- Paper <- Author -> Paper -> Topic",
        "limitations": [
            "Only top 10 authors and up to 5 shared papers are passed to the LLM.",
            "community_id is an Author property; not a Paper property.",
            "Shared-topic Paper and independent Papers across topics are different cases.",
        ],
    }, authors


def trend_evidence(topic, year_min=None, year_max=None):
    rows = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE coalesce(t.id,t.topic_id) = $topic
          AND p.year IS NOT NULL
          AND ($year_min IS NULL OR toInteger(p.year) >= $year_min)
          AND ($year_max IS NULL OR toInteger(p.year) <= $year_max)
        RETURN toInteger(p.year) AS year, count(DISTINCT p) AS papers
        ORDER BY year
    """, {'topic': topic['id'], 'year_min': year_min, 'year_max': year_max})
    return {
        'type': 'trend', 'topic': topic['name'], 'year_min':year_min,
        'year_max':year_max, 'count_with_year': sum(x['papers'] for x in rows),
        'by_year': rows, 'query_path': 'Topic <- Paper -> filtered year',
        'limitations': ['Only papers in this corpus and time interval are counted.',
                        'Coverage is not uniform across years; no global trend inference.'],
    }, rows


def compare_trends_evidence(topic_a, topic_b, year_min=None, year_max=None):
    # Compare on identical year boundaries and use distinct Paper counts.
    params={'a':topic_a['id'],'b':topic_b['id'], 'lo':year_min,'hi':year_max}
    rows=query("""
        MATCH (p:Paper) WHERE p.year IS NOT NULL
          AND ($lo IS NULL OR toInteger(p.year)>=$lo)
          AND ($hi IS NULL OR toInteger(p.year)<=$hi)
        WITH toInteger(p.year) AS year, collect(DISTINCT p) AS all_papers
        UNWIND all_papers AS p
        OPTIONAL MATCH (p)-[:HAS_TOPIC]->(t:Topic)
        WITH year, p, collect(DISTINCT coalesce(t.id,t.topic_id)) AS t_ids
        RETURN year, count(DISTINCT p) AS corpus_papers,
               count(DISTINCT CASE WHEN $a IN t_ids THEN p END) AS topic_a,
               count(DISTINCT CASE WHEN $b IN t_ids THEN p END) AS topic_b
        ORDER BY year
    """,params)
    return {'type':'compare_trends','topics':[topic_a['name'],topic_b['name']],
            'year_min':year_min,'year_max':year_max, 'by_year':rows,
            'query_path':'Paper -> Year + HAS_TOPIC (two comparable series)',
            'limitations':['Counts are corpus-specific and can overlap across topics.',
                           'Partial recent years and sampling bias may affect trends.']},rows


def author_year_evidence(author, year_min, year_max):
    if year_min is None or year_max is None:
        raise ValueError('Câu hỏi cần có năm công bố cụ thể.')
    papers=query("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
        WHERE coalesce(a.id,a.author_id)=$author_id
          AND toInteger(p.year)>=$lo AND toInteger(p.year)<=$hi
        RETURN DISTINCT coalesce(p.id,p.paper_id) AS paper_id,
               coalesce(p.name,p.title) AS title, toInteger(p.year) AS year
        ORDER BY year DESC,title
    """, {'author_id':author['id'],'lo':year_min,'hi':year_max})
    return {'type':'author_year','author':author,'year_min':year_min,'year_max':year_max,
            'papers':papers,'count':len(papers),
            'query_path':'Author -> AUTHORED -> Paper WHERE year bounded'},papers


def paper_citation_evidence(title_a, title_b):
    records=query("""
        MATCH (p:Paper) WHERE toLower(trim(coalesce(p.name,p.title,'')))=$title_a
        WITH collect(p) AS aa
        MATCH (q:Paper) WHERE toLower(trim(coalesce(q.name,q.title,'')))=$title_b
        RETURN [p IN aa | {id:coalesce(p.id,p.paper_id), title:coalesce(p.name,p.title)}] AS sources,
               collect({id:coalesce(q.id,q.paper_id),title:coalesce(q.name,q.title)}) AS targets
    """,{'title_a':title_a.strip().lower(),'title_b':title_b.strip().lower()})
    if not records or len(records[0]['sources'])!=1 or len(records[0]['targets'])!=1:
        return {'type':'paper_citation','resolved':False, 'sources':records[0]['sources'] if records else [],
                'targets':records[0]['targets'] if records else []},[]
    source,target=records[0]['sources'][0],records[0]['targets'][0]
    rel=query("""
        MATCH (p:Paper)-[r:CITES]->(q:Paper)
        WHERE coalesce(p.id,p.paper_id)=$a AND coalesce(q.id,q.paper_id)=$b
        RETURN count(r)>0 AS cites
    """,{'a':source['id'],'b':target['id']})
    has=bool(rel and rel[0]['cites'])
    return {'type':'paper_citation','resolved':True,'source':source,'target':target,
            'cites':has,'query_path':'Exact Paper A -[:CITES]-> Exact Paper B',
            'limitations':['Direct CITES within the available corpus only; missing edge does not disprove an external citation.']},rel

def path_evidence(a, b):
    """Unweighted shortest path over the NEW graph's canonical CO_AUTHOR edges."""
    rows = query("""
        MATCH (a:Author {id:$a}), (b:Author {id:$b})
        MATCH path=shortestPath((a)-[:CO_AUTHOR*..13]-(b))
        RETURN length(path) AS hops,
               [n IN nodes(path) | {
                   id:n.id, name:n.name, community_id:n.community_id
               }] AS authors
    """, {"a": a["id"], "b": b["id"]})
    if not rows:
        return {
            "type": "author_path", "found": False,
            "authors_queried": [a["name"], b["name"]],
            "query_path": "Author -[:CO_AUTHOR*..13]- Author",
            "limitations": [
                "No path found within 13 hops; a longer path may exist.",
                "No path across disconnected components.",
            ],
        }, []
    first = rows[0]
    steps = []
    for x, y in zip(first["authors"], first["authors"][1:]):
        paper_rows = query("""
            MATCH (a:Author {id:$a})-[:AUTHORED]->(p:Paper)
                  <-[:AUTHORED]-(b:Author {id:$b})
            RETURN DISTINCT p.id AS paper_id,
                   coalesce(p.name,p.title) AS title, p.year AS year
            ORDER BY year DESC, title LIMIT 3
        """, {"a": x["id"], "b": y["id"]})
        steps.append({"from_author": x["name"], "to_author": y["name"],
                      "joint_papers": paper_rows})
    return {
        "type": "author_path", "found": True, "hops": first["hops"],
        "authors_on_path": first["authors"], "steps": steps,
        "query_path": "Author -[:CO_AUTHOR]- ... -[:CO_AUTHOR]- Author",
        "limitations": [
            "Shortest path by hop count (unweighted) in up to 13 hops.",
            "Joint papers verify each hop via AUTHORED; an edge without paper evidence is flagged.",
            "Community membership alone is not evidence of coauthorship.",
        ],
    }, steps


def community_bridge_evidence():
    """Global Louvain bridge evidence; no topic claims without a topic filter."""
    coverage = query("""
        MATCH (a:Author)
        RETURN count(a) AS total_authors,
               count(a.community_id) AS classified_authors
    """)[0]
    if not coverage["classified_authors"]:
        return {
            "type": "community_bridge", "available": False,
            "coverage": coverage,
            "limitations": ["Louvain community_id has not been computed on Author nodes."],
        }, []
    counts = query("""
        MATCH (a:Author)-[:CO_AUTHOR]-(b:Author)
        WHERE a.id < b.id AND a.community_id IS NOT NULL
          AND b.community_id IS NOT NULL AND a.community_id <> b.community_id
        RETURN count(*) AS cross_community_pairs,
               count(DISTINCT a.community_id) AS source_community_count
    """)[0]
    # Rank candidates by cross-community links recomputed from canonical CO_AUTHOR,
    # so the display does not depend on stale precomputed degree properties.
    leaders = query("""
        MATCH (a:Author)-[:CO_AUTHOR]-(b:Author)
        WHERE a.community_id IS NOT NULL AND b.community_id IS NOT NULL
          AND a.community_id <> b.community_id
        WITH a, count(DISTINCT b) AS external_partners,
             count(DISTINCT b.community_id) AS connected_communities
        RETURN a.id AS id, a.name AS name,
               a.community_id AS community_id,
               external_partners, connected_communities
        ORDER BY external_partners DESC, connected_communities DESC, name
        LIMIT 10
    """)
    # Show actual Author pairs from multiple communities and shared Paper proof.
    links = query("""
        MATCH (a:Author)-[:CO_AUTHOR]-(b:Author)
        WHERE a.id < b.id AND a.community_id IS NOT NULL
          AND b.community_id IS NOT NULL AND a.community_id <> b.community_id
        WITH DISTINCT a, b
        ORDER BY a.name, b.name LIMIT 12
        OPTIONAL MATCH (a)-[:AUTHORED]->(p:Paper)<-[:AUTHORED]-(b)
        WITH a,b, collect(DISTINCT p)[0..2] AS papers
        RETURN a.name AS author_a, a.community_id AS community_a,
               b.name AS author_b, b.community_id AS community_b,
               [p IN papers WHERE p IS NOT NULL | {
                   paper_id:p.id, title:coalesce(p.name,p.title), year:p.year
               }] AS shared_papers
    """)
    evidence = {
        "type": "community_bridge", "available": True,
        "coverage": coverage,
        "cross_community_author_pairs": counts["cross_community_pairs"],
        "top_bridge_researchers": leaders,
        "sample_collaboration_links": links,
        "query_path": "Author -[:CO_AUTHOR]- Author + Author.community_id; shared Paper via AUTHORED",
        "limitations": [
            "Global network: no Topic filter applied to these counts.",
            "A bridge is ranked by cross-community neighbor count, NOT betweenness centrality.",
            "Only 12 example cross-community coauthor edges are shown.",
            "Louvain community IDs are structural labels, not research Topic IDs.",
        ],
    }
    return evidence, leaders


def verified_relational_answer(evidence):
    """Deterministic facts for relations; prevents LLM denying verified evidence."""
    if evidence["type"] == "author_path":
        if not evidence["found"]:
            return "**Chưa tìm thấy đường cộng tác trong tối đa 13 bước.** Kết quả không phủ nhận đường dài hơn hoặc thuộc thành phần liên thông khác."
        nodes = evidence["authors_on_path"]
        sequence = " → ".join(x.get("name") or x["id"] for x in nodes)
        supported = sum(bool(s["joint_papers"]) for s in evidence["steps"])
        return (f"**Đường cộng tác ngắn nhất: {evidence['hops']} bước.**\n\n"
                f"{sequence}\n\n"
                f"**Bằng chứng:** {supported}/{len(evidence['steps'])} bước có bài báo chung "
                "được xác minh từ quan hệ `AUTHORED`. Chi tiết từng bước ở bảng phía trên.")
    if evidence["type"] == "community_bridge":
        if not evidence["available"]:
            return "**Chưa có community_id của Louvain trên các tác giả**, cần chạy SNA trước."
        links = evidence["sample_collaboration_links"]
        verified = sum(bool(x["shared_papers"]) for x in links)
        lines = [
            f"**Có {evidence['cross_community_author_pairs']:,} cặp đồng tác giả khác cộng đồng Louvain** "
            "trong toàn mạng hiện tại (không lọc theo Topic).",
            f"Trong {len(links)} cạnh ví dụ, {verified} cạnh có bài báo chung được truy xuất từ `AUTHORED`.",
            "**Một số tác giả có nhiều đối tác ở cộng đồng khác:**",
        ]
        for person in evidence["top_bridge_researchers"][:5]:
            lines.append(f"- {person['name']} (community {person['community_id']}): "
                         f"{person['external_partners']} đối tác khác cộng đồng, "
                         f"kết nối {person['connected_communities']} cộng đồng khác.")
        lines.append("*Lưu ý:* Đây là degree liên cộng đồng, không phải betweenness centrality; "
                     "community Louvain không đồng nghĩa với Topic.")
        return "\n\n".join(lines)
    return None


@st.cache_resource
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


# Relation words often attract papers ABOUT citations rather than papers
# whose citation links the user wants to inspect. Remove only the task wrapper;
# retain the actual academic subject for semantic retrieval.
RETRIEVAL_WRAPPERS = (
    r"\bwhat direct paper[- ]to[- ]paper citations can be verified among\b",
    r"\bare there citation links between\b",
    r"\bwhich retrieved papers cite other retrieved papers\b",
    r"\bdo the retrieved papers on\b",
    r"\bwho authored the retrieved studies about\b",
    r"\bidentify authors shared across retrieved studies on\b",
    r"\bfind authors shared by multiple retrieved papers on\b",
    r"\bwhich researchers are associated with\b",
    r"\bretrieved (?:work|papers|studies|literature) (?:on|about|in)\b",
    r"\bthe retrieved\b", r"\bretrieved\b",
    r"\bshare researchers\b", r"\bshare any authors\b",
    r"\bdo the papers\b", r"\bwho are the authors of\b",
    r"\bplease\b", r"\bcan be verified\b",
)
STOP_WORDS = {
    "a", "an", "the", "is", "are", "of", "in", "on", "and", "or", "for",
    "to", "with", "from", "by", "about", "which", "what", "who", "how",
    "papers", "paper", "studies", "study", "research", "researchers", "work",
    "retrieved", "authors", "author", "among", "between", "direct", "links",
    "citation", "citations", "cite", "citing", "their", "these", "those",
    "do", "does", "any", "can", "we", "there", "verified", "verify",
    "analysis", "analyse", "identify", "find", "summarize", "studied",
}


def search_subject(question):
    q = norm(question)
    # Avoid rewriting ordinary substantive research questions too aggressively.
    if semantic_intent(question) in {"citations", "shared_authors", "authors"}:
        for pattern in RETRIEVAL_WRAPPERS:
            q = re.sub(pattern, " ", q, flags=re.I)
        q = re.sub(r"\b(?:papers|studies|work)\b", " ", q)
        q = re.sub(r"\s+", " ", q).strip(" .?!")
    return q if len(q.split()) >= 2 else question


def subject_tokens(question):
    # Name / phrase tokens provide a low-cost second signal against off-topic hits.
    return {w for w in re.findall(r"[a-z0-9]+", norm(search_subject(question)))
            if len(w) > 2 and w not in STOP_WORDS}


def lexical_relevance(question, title, abstract):
    terms = subject_tokens(question)
    if not terms:
        return 0.0
    title_tokens = set(re.findall(r"[a-z0-9]+", norm(title)))
    abstract_tokens = set(re.findall(r"[a-z0-9]+", norm(abstract)))
    title_hit = len(terms & title_tokens) / len(terms)
    abstract_hit = len(terms & abstract_tokens) / len(terms)
    return round(0.8 * title_hit + 0.2 * abstract_hit, 4)


@st.cache_data(ttl=300, show_spinner=False)
def semantic_evidence(question, top_k):
    subject = search_subject(question)
    if suspected_vietnamese(question):
        subject = normalize_vietnamese_retrieval(subject)
    vector = embedder().encode(subject, normalize_embeddings=True).tolist()
    # Candidate pool > top_k; rerank locally, without extra LLM calls.
    candidate_k = max(12, top_k * 4)
    matches = query("""
        CALL db.index.vector.queryNodes($index, $candidate_k, $vector)
        YIELD node, score
        WHERE node:Paper AND node.paper_id IS NOT NULL
        RETURN node.paper_id AS paper_id, score AS similarity,
               node.title AS title,
               substring(coalesce(node.abstract, ''), 0, 450) AS abstract_excerpt
        ORDER BY similarity DESC
    """, {"index": VECTOR_INDEX, "candidate_k": candidate_k, "vector": vector})
    for match in matches:
        match["lexical_score"] = lexical_relevance(
            subject, match.get("title"), match.get("abstract_excerpt"))
        # Gentle lexical reranking. Do not treat lexical match as factual validity.
        match["rerank_score"] = float(match["similarity"]) + 0.12 * match["lexical_score"]
    matches.sort(key=lambda m: (-m["rerank_score"], -m["similarity"], str(m["paper_id"])))
    if suspected_vietnamese(question):
        # Do not return off-topic top-k results and label them verified.
        matches = [m for m in matches if m['lexical_score'] >= 0.15]
    matches = matches[:top_k]
    paper_ids = [m["paper_id"] for m in matches]
    if not paper_ids:
        return {
            "type": "semantic", "question": question,
            "retrieved_papers": [], "verified_shared_authors": [],
            "verified_citations_between_retrieved_papers": [],
            "query_path": "Question -> embedding -> Paper",
            "limitations": ["No papers retrieved."],
        }, []

    # Fetch each relation independently; avoid OPTIONAL MATCH fan-out.
    base = query("""
        MATCH (p:Paper)
        WHERE p.paper_id IN $ids
        RETURN p.paper_id AS paper_id, p.title AS title, p.year AS year,
               substring(coalesce(p.abstract, ''), 0, 450) AS abstract_excerpt
    """, {"ids": paper_ids})
    authors = query("""
        MATCH (a:Author)-[:AUTHORED]->(p:Paper)
        WHERE p.paper_id IN $ids
        RETURN p.paper_id AS paper_id, a.author_id AS id,
               a.name AS name, a.community_id AS community_id
        ORDER BY paper_id, name
    """, {"ids": paper_ids})
    topics = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE p.paper_id IN $ids
        RETURN p.paper_id AS paper_id, t.name AS name
        ORDER BY paper_id, name
    """, {"ids": paper_ids})
    citations = query("""
        MATCH (p:Paper)-[:CITES]->(c:Paper)
        WHERE p.paper_id IN $ids AND c.paper_id IN $ids
        RETURN DISTINCT p.paper_id AS citing_id, c.paper_id AS cited_id
    """, {"ids": paper_ids})

    base_by_id = {r["paper_id"]: r for r in base}
    papers = []
    for rank, match in enumerate(matches, 1):
        pid = match["paper_id"]
        if pid not in base_by_id:
            continue
        p = dict(base_by_id[pid])
        p["reference"] = f"P{rank}"
        p["similarity"] = round(match["similarity"], 4)
        p["lexical_relevance"] = match["lexical_score"]
        p["rerank_score"] = round(match["rerank_score"], 4)
        # Do not truncate author lists: author questions need complete metadata.
        p["authors"] = [{"id": a["id"], "name": a["name"],
                         "community_id": a["community_id"]}
                        for a in authors if a["paper_id"] == pid and a["id"]]
        p["topics"] = [t["name"] for t in topics if t["paper_id"] == pid][:5]
        papers.append(p)

    author_map = defaultdict(lambda: {"name": "", "paper_refs": set()})
    for p in papers:
        for a in p["authors"]:
            author_map[a["id"]]["name"] = a["name"]
            author_map[a["id"]]["paper_refs"].add(p["reference"])
    shared = sorted([
        {"name": a["name"], "papers": sorted(a["paper_refs"])}
        for a in author_map.values() if len(a["paper_refs"]) > 1
    ], key=lambda a: a["name"])
    ref_by_id = {p["paper_id"]: p["reference"] for p in papers}
    verified_citations = sorted([
        {"citing": ref_by_id[c["citing_id"]], "cited": ref_by_id[c["cited_id"]]}
        for c in citations if c["citing_id"] in ref_by_id and c["cited_id"] in ref_by_id
    ], key=lambda r: (r["citing"], r["cited"]))
    return {
        "type": "semantic", "question": question,
        "retrieval_subject": subject,
        "retrieval_strategy": "vector_candidates_plus_lexical_rerank",
        "candidate_pool_size": candidate_k,
        "retrieved_papers": papers,
        "verified_shared_authors": shared,
        "verified_citations_between_retrieved_papers": verified_citations,
        "query_path": "Question -> subject extraction -> vector candidates -> lexical rerank -> Paper -> Author / Topic / CITES",
        "limitations": [
            "Only top-k retrieved papers are evaluated, not the entire corpus.",
            "Keyword reranking improves relevance heuristically; it does not prove topical relevance.",
            "Abstract excerpts are incomplete; topic labels are classification metadata.",
            "Direct CITES links checked only among the retrieved papers.",
            "community_id belongs to Author, not Paper.",
        ],
    }, papers


def requested_paper_identity(question):
    """Return exact title/OpenAlex ID for a paper-author request only."""
    if semantic_intent(question) != 'authors':
        return None
    openalex = re.search(r'https?://openalex\.org/W\d+|\bW\d{6,}\b', question, re.I)
    if openalex:
        value=openalex.group(0)
        if re.fullmatch(r'W\d+',value,re.I):value='https://openalex.org/'+value.upper()
        return {'paper_id':value,'title':None}
    titles=extract_quoted_titles(question)
    if titles:
        return {'paper_id':None,'title':titles[0]}
    unquoted=re.match(r'^\s*(?:who (?:are the authors of|is the author of|authored|wrote)|ai la tac gia cua|tac gia cua)\s+(.+?)\s*[?.!]*$',norm(question),re.I)
    if unquoted:
        title=unquoted.group(1).strip(' "\'?.!')
        if title and not any(w in title for w in ('retrieved','studies about','papers about','papers on')):
            return {'paper_id':None,'title':title}
    return None

def exact_paper_author_evidence(question, identity):
    """Resolve one *exact* Paper node and fetch its verified AUTHORED edges."""
    matches = query("""
        MATCH (p:Paper)
        WHERE ($paper_id IS NOT NULL AND
               (p.id = $paper_id OR p.paper_id = $paper_id))
           OR ($paper_id IS NULL AND
               toLower(trim(coalesce(p.name, p.title, ''))) = $title)
        RETURN coalesce(p.id, p.paper_id) AS paper_id,
               coalesce(p.name, p.title) AS title, p.year AS year,
               substring(coalesce(p.abstract, ''), 0, 450) AS abstract_excerpt
        ORDER BY paper_id
        LIMIT 10
    """, {
        "paper_id": identity["paper_id"],
        "title": (identity["title"] or "").strip().lower(),
    })
    if len(matches) != 1:
        # Zero or ambiguous exact matches must not be answered with semantic neighbors.
        return None, matches
    paper = dict(matches[0])
    paper_id = paper["paper_id"]
    author_rows = query("""
        MATCH (p:Paper)-[:AUTHORED]-(a:Author)
        WHERE coalesce(p.id, p.paper_id) = $paper_id
        RETURN DISTINCT coalesce(a.id, a.author_id) AS id,
               a.name AS name, a.community_id AS community_id
        ORDER BY name
    """, {"paper_id": paper_id})
    topic_rows = query("""
        MATCH (p:Paper)-[:HAS_TOPIC]->(t:Topic)
        WHERE coalesce(p.id, p.paper_id) = $paper_id
        RETURN DISTINCT t.name AS name ORDER BY name LIMIT 5
    """, {"paper_id": paper_id})
    paper.update({
        "reference": "P1", "similarity": 1.0,
        "lexical_relevance": 1.0,
        "authors": [a for a in author_rows if a.get("id")],
        "topics": [t["name"] for t in topic_rows if t.get("name")],
    })
    evidence = {
        "type": "semantic", "question": question,
        "entity_resolution": "exact", "requested_paper": identity,
        "retrieval_strategy": "exact_paper_id_or_title_then_AUTHORED",
        "retrieval_subject": identity["title"] or identity["paper_id"],
        "retrieved_papers": [paper],
        "verified_shared_authors": [],
        "verified_citations_between_retrieved_papers": [],
        "query_path": "Exact Paper title/OpenAlex ID -> Paper -> AUTHORED -> Author",
        "limitations": [
            "Exact title/ID identifies the Paper; AUTHORED edges establish its authors.",
            "If no AUTHORED edges exist, author metadata is unavailable in this database.",
        ],
    }
    return evidence, [paper]


def semantic_intent(question):
    q=norm(without_quoted_titles(question))
    shared=('shared author','share any author','share researcher','share any researcher',
            'authors shared','author shared','tac gia chung','chung tac gia','dong tac gia chung')
    citation=('cite other','citation link','direct paper-to-paper citation','trich dan lan nhau',
              'trich dan truc tiep','cites which','paper citations','which papers cite')
    author=('who authored','who are the authors','who is the author','which authors',
            'which researchers','who wrote','tac gia la ai','nhung tac gia nao',
            'ai la tac gia','tac gia cua')
    if any(x in q for x in shared):return 'shared_authors'
    if any(x in q for x in citation) or re.search(r'\b(?:does|do|did)\b.*\bcit(?:e|es|ed)\b',q):return 'citations'
    if any(x in q for x in author):return 'authors'
    return 'summary' 

def safe_paper_url(paper_id):
    """Expose links only for canonical OpenAlex IDs; never trust arbitrary URLs."""
    if isinstance(paper_id, str) and re.fullmatch(r"https://openalex\.org/W[0-9]+", paper_id):
        return paper_id
    return None


def paper_reference_link(p):
    """Markdown source label including a stable OpenAlex link when present."""
    ref = p["reference"]
    url = safe_paper_url(p.get("paper_id"))
    return f"[{ref}]({url})" if url else ref


def citation_details(evidence):
    """Resolve P# citation edges to stable paper IDs (no inference)."""
    papers = {p["reference"]: p for p in evidence.get("retrieved_papers", [])}
    items = []
    for link in evidence.get("verified_citations_between_retrieved_papers", []):
        source = papers.get(link.get("citing"))
        target = papers.get(link.get("cited"))
        if source and target:
            items.append({"citing": source, "cited": target})
    return items


def verified_semantic_answer(question, evidence):
    """Readable, deterministic answer; all factual claims come from Neo4j."""
    kind = semantic_intent(question)
    papers = evidence["retrieved_papers"]
    if not papers or kind == "summary":
        return None
    number = len(papers)
    if kind == "authors":
        header = ("**Đã xác định chính xác bài báo được hỏi trong Neo4j.** "
                  if evidence.get("entity_resolution") == "exact" else
                  f"**Đã tìm thấy {number} bài báo liên quan đến truy vấn.** ")
        lines = [header + "Dưới đây là tác giả được ghi nhận qua quan hệ AUTHORED:"]
        for p in papers:
            names = [a["name"] for a in p["authors"] if a.get("name")]
            line = f"- **{paper_reference_link(p)} — {p['title']}**"
            if p.get("year") is not None:
                line += f" ({p['year']})"
            line += ": " + (", ".join(names) if names else "Chưa có metadata tác giả.")
            lines.append(line)
        lines.append("\n*Ý nghĩa:* Đây là danh sách tác giả của các bài đã truy xuất, "
                     "không phải danh sách đầy đủ nhà nghiên cứu trong toàn ngành.")
        return "\n\n".join(lines)
    if kind == "shared_authors":
        shared = evidence["verified_shared_authors"]
        if shared:
            lines = [f"**Có. Trong {number} bài báo được truy xuất, "
                     f"Neo4j xác minh được {len(shared)} tác giả xuất hiện ở nhiều bài:**"]
            for a in shared:
                refs = a["papers"]
                paper_desc = []
                for ref in refs:
                    match = next((p for p in papers if p["reference"] == ref), None)
                    label = paper_reference_link(match) if match else ref
                    if match and match.get("year"):
                        label += f" ({match['year']})"
                    paper_desc.append(label)
                lines.append(f"- **{a['name']}** xuất hiện trong {len(refs)} bài: " + ", ".join(paper_desc) + ".")
            lines.append("\n**Nhận xét:** Những tác giả trên cùng xuất hiện trong danh sách "
                         "tác giả của nhiều công trình. Điều này xác minh sự giao thoa "
                         "tác giả, không tự động chứng minh các mối quan hệ khác ngoài dữ liệu.")
            lines.append(f"*Phạm vi:* Chỉ {number} bài báo đang xét, không phải toàn bộ mạng học thuật.")
            return "\n\n".join(lines)
        return (f"**Chưa tìm thấy tác giả chung trong {number} bài báo đã truy xuất.** "
                "Các danh sách tác giả trả về không có ID trùng nhau. "
                "Kết quả này không loại trừ quan hệ giữa họ ở những bài báo khác trong đồ thị.")
    links = evidence["verified_citations_between_retrieved_papers"]
    if links:
        lines = [f"**Có {len(links)} quan hệ trích dẫn trực tiếp được Neo4j xác minh "
                 f"trong {number} bài báo:**"]
        for e in citation_details(evidence):
            source, target = e["citing"], e["cited"]
            lines.append(f"- **{paper_reference_link(source)}** — {source['title']} "
                         f"({source.get('year', 'không rõ năm')}) "
                         f"**trích dẫn** **{paper_reference_link(target)}** — "
                         f"{target['title']} ({target.get('year', 'không rõ năm')}).")
        lines.append("*Phạm vi:* Chỉ xét cạnh `CITES` trực tiếp giữa các bài đã truy xuất.")
        return "\n\n".join(lines)
    return (f"**Không phát hiện cạnh `CITES` trực tiếp giữa {number} bài báo được truy xuất.** "
            "Đây là kết quả kiểm tra trên tập top-k hiện tại; không có nghĩa "
            "những bài báo liên quan ở nơi khác trong corpus không trích dẫn nhau.")


def verified_explanation_evidence(question, evidence):
    """Minimize LLM input; preserve deterministic factual answer separately."""
    kind = semantic_intent(question)
    papers = evidence["retrieved_papers"]
    basic = [{"reference": p["reference"], "title": p["title"],
              "year": p.get("year"), "abstract_excerpt": p.get("abstract_excerpt", "")[:220]}
             for p in papers]
    result = {"question": question, "intent": kind, "retrieved_papers": basic,
              "limitations": evidence["limitations"]}
    if kind == "shared_authors":
        result["verified_shared_authors"] = evidence["verified_shared_authors"]
    elif kind == "authors":
        for b, p in zip(basic, papers):
            b["authors"] = [a["name"] for a in p["authors"] if a.get("name")]
    elif kind == "citations":
        result["verified_citations_between_retrieved_papers"] = evidence["verified_citations_between_retrieved_papers"]
    return result


def llm_explain_verified(question, evidence):
    """Optional interpretation only; deterministic answer is shown separately."""
    kind = semantic_intent(question)
    facts = verified_explanation_evidence(question, evidence)
    # No full VERIFIED_ANSWER in the prompt: prevents simply paraphrasing it.
    if kind == "authors":
        for paper in facts["retrieved_papers"]:
            paper.pop("authors", None)
        facts["author_count_by_paper"] = [
            {"reference": p["reference"], "count": len(p.get("authors", []))}
            for p in evidence["retrieved_papers"]
        ]
    if kind == "shared_authors":
        facts["verified_shared_authors"] = [
            {"papers": x["papers"], "count": len(x["papers"])}
            for x in evidence["verified_shared_authors"]
        ]
    system = (
        "Bạn là trợ lý phân tích học thuật. Chỉ viết phần NHẬN XÉT / Ý NGHĨA "
        "của kết quả đã được Neo4j xác minh, bằng tiếng Việt, 2-3 câu (tối đa 65 từ). "
        "Người dùng ĐÃ THẤY danh sách tác giả và quan hệ, vì vậy TUYỆT ĐỐI KHÔNG "
        "liệt kê lại tác giả, tên bài, năm hay danh sách [P1]/[P2]/[P3]. "
        "Không chép hay tóm tắt lại đáp án. Không nói chung chung về GraphRAG. "
        "Nói ý nghĩa của kết quả với phạm vi top-k và một giới hạn quan trọng. "
        "Không suy ra cùng phương pháp, cùng cộng đồng hay cộng tác trực tiếp "
        "khi bằng chứng không xác minh. Không bịa. Không xuất thinking."
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "QUESTION:\n" + question +
             "\nVERIFIED_FACTS_JSON:\n" + json.dumps(facts, ensure_ascii=False)}
        ],
        "stream": True,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 120},
    }
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=(10, 600)) as response:
        response.raise_for_status()
        done = False
        for line in response.iter_lines():
            if not line:
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(item["error"])
            chunk = (item.get("message") or {}).get("content", "")
            if chunk:
                yield chunk
            if item.get("done"):
                done = True
                if item.get("done_reason") != "stop":
                    yield "\n\n⚠️ Phần diễn giải có thể chưa hoàn chỉnh."
                break
        if not done:
            yield "\n\n⚠️ Stream diễn giải kết thúc sớm."


def compact_llm_evidence(evidence):
    """Keep only evidence needed for summarization on resource-limited CPU."""
    if evidence.get("type") != "semantic":
        return evidence
    return {
        "type": "semantic", "question": evidence["question"],
        "retrieved_papers": [{
            "reference": p["reference"], "title": p["title"],
            "year": p["year"], "abstract_excerpt": p["abstract_excerpt"],
            "topics": p["topics"],
        } for p in evidence["retrieved_papers"]],
        "limitations": evidence["limitations"],
        "verified_citations_between_retrieved_papers": evidence.get("verified_citations_between_retrieved_papers", []),
        "verified_shared_authors": evidence.get("verified_shared_authors", []),
        "reference_map": {p["reference"]: p["paper_id"] for p in evidence["retrieved_papers"]},
    }


def llm_stream(question, evidence):
    system = """Bạn là trợ lý phân tích học thuật, chỉ sử dụng EVIDENCE_JSON.
Không bịa tác giả, bài báo, kết quả thực nghiệm, quan hệ cộng tác hay citation.
community_id là thuộc tính Author, KHÔNG phải Paper.
Không suy ra hai tác giả cộng tác vì cùng community_id.
Chỉ khẳng định trích dẫn nếu có trong verified_citations_between_retrieved_papers hoặc steps.
Không kết luận quan hệ không tồn tại trong toàn bộ đồ thị khi chưa kiểm tra.
Nếu được cung cấp 1 phần top-k dữ liệu, nói rõ giới hạn.
Không suy luận phương pháp hay kết quả nghiên cứu chỉ từ topic hoặc tiêu đề citation.
Nếu câu hỏi liên quan PageRank nhưng evidence không nói PageRank, nêu rõ thiếu bằng chứng.
Giữ tiêu đề bài báo nguyên văn khi đề cập.
Nếu có reference P1/P2, gắn [P1]/[P2] vào nhận định tương ứng.
Với đường đi, mô tả từng hop và paper chứng minh; nếu thiếu chứng cứ, nêu thiếu.
Với trend, chỉ diễn giải số lượng trong corpus, tránh suy luận toàn ngành.
Trả lời tiếng Việt khoảng 100-150 từ, tập trung vào bằng chứng. Không xuất thinking."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "QUESTION:\n" + question + "\nEVIDENCE_JSON:\n" + json.dumps(evidence, ensure_ascii=False, default=str)},
        ],
        "stream": True,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 450},
    }
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=(10, 600)) as response:
        response.raise_for_status()
        saw_done = False
        for line in response.iter_lines():
            if not line:
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(item["error"])
            chunk = (item.get("message") or {}).get("content", "")
            if chunk:
                yield chunk
            if item.get("done"):
                saw_done = True
                if item.get("done_reason") != "stop":
                    yield "\n\n⚠️ Phản hồi chưa hoàn chỉnh: " + str(item.get("done_reason"))
                break
        if not saw_done:
            yield "\n\n⚠️ Stream kết thúc trước khi nhận tín hiệu done."


def source_appendix(evidence):
    papers=evidence.get('retrieved_papers',[])
    if not papers:return ''
    return '\n\n**Nguồn đã truy xuất:** ' + ' · '.join(paper_reference_link(p) for p in papers)


def suspected_vietnamese(question):
    q=norm(question)
    return any(x in q for x in ('nhung tac gia','tac gia nao','nghien cuu','bai bao','cong dong',
                               'trich dan','phat hien','do thi','tim kiem'))


def normalize_vietnamese_retrieval(question):
    # Controlled domain vocabulary; preserve titles and OpenAlex IDs.
    q=norm(question)
    mapping=[('nhung tac gia nao nghien cuu','authors of papers about'),
             ('tac gia nao nghien cuu','authors of papers about'),
             ('phat hien cong dong con trong do thi','sub-community graph detection'),
             ('cong dong con','sub-community'),('mang than kinh do thi','graph neural networks'),
             ('he thong goi y','recommender systems'),('do thi tri thuc','knowledge graph'),
             ('trich dan','citation'),('tac gia','authors'),('bai bao','papers'),
             ('nghien cuu','research'),('phat hien','detection'),('do thi','graph')]
    for a,b in mapping:q=q.replace(a,b)
    return q


st.title("🧭 GraphRAG — Research Assistant")
st.caption("Question → rule-based intent detection → parameterized Neo4j → verified evidence → Qwen3 4B Instruct")
st.info("Tìm kiếm ngữ nghĩa + xác minh quan hệ Neo4j. Với câu hỏi về tác giả hoặc cạnh quan hệ, hệ thống ưu tiên câu trả lời từ dữ liệu xác minh; Qwen giải thích các câu hỏi tổng hợp.")
# Group example QUESTIONS by capability. This is not a manual router:
# the user's actual free-text question still determines the detected intent.
QUESTION_EXAMPLES = {
    "Tự nhập câu hỏi": [],
    "Tìm kiếm và tổng hợp nghiên cứu": [
        "What are the main research themes in graph neural networks for recommender systems?",
        "Graph mining and community detection",
    ],
    "Tìm tác giả của bài báo": [
        "Who authored the retrieved studies about detecting sub-community graphs?",
    ],
    "Tìm tác giả chung giữa các bài báo": [
        "Do the retrieved papers on sub-community graph mining share researchers?",
    ],
    "Kiểm tra quan hệ trích dẫn": [
        'Does "Detection of Sub Community Graph in N Community Graphs using Graph Mining" cite "An approach to detect sub-community graph in n-community graphs using graph mining techniques"?',
        "Are there citation links between the retrieved sub-community graph mining papers?",
        "What direct paper-to-paper citations can be verified among retrieved work on community detection?",
    ],
    "So sánh và giao thoa hai chủ đề": [
        "Compare Recommender Systems and Advanced Graph Neural Networks",
    ],
    "Xu hướng công bố theo năm": [
        "Research trends over time for Recommender Systems",
    ],
    "Đường đi cộng tác giữa hai tác giả": [
        "What is the shortest co-authorship path between Yurong Zhong and Aarash Feizi?",
        "Shortest path between Chen Gao and Xiangnan He",
    ],
    "Cầu nối Louvain giữa các cộng đồng": [
        "What evidence supports collaboration between researchers from different Louvain communities?",
    ],
}

# Streamlit selectbox has no native optgroup support; prefix each question with
# its group label so users can pick a grouped example from a SINGLE dropdown.
EXAMPLE_CHOICES = [("(Tự nhập câu hỏi)", None)]
for _group, _questions in QUESTION_EXAMPLES.items():
    for _example in _questions:
        EXAMPLE_CHOICES.append((f"{_group}  ·  {_example}", _example))
EXAMPLE_LOOKUP = dict(EXAMPLE_CHOICES)

if "graphrag_question" not in st.session_state:
    st.session_state["graphrag_question"] = ""
if "graphrag_example_choice" not in st.session_state:
    st.session_state["graphrag_example_choice"] = EXAMPLE_CHOICES[0][0]


def _apply_example_choice():
    # Users may edit the question after selecting a sample; no routing is forced.
    example = EXAMPLE_LOOKUP[st.session_state["graphrag_example_choice"]]
    if example is not None:
        st.session_state["graphrag_question"] = example


st.selectbox(
    "Chọn câu hỏi mẫu (theo nhóm) — hoặc tự nhập bên dưới",
    options=[label for label, _ in EXAMPLE_CHOICES],
    key="graphrag_example_choice",
    on_change=_apply_example_choice,
)
question = st.text_area("Research question", key="graphrag_question", height=90)
st.caption("Câu hỏi mẫu chỉ hỗ trợ nhập nhanh; có thể chỉnh sửa hoặc tự viết câu hỏi. "
           "GraphRAG tự nhận diện intent từ nội dung câu hỏi.")

try:
    topics, authors = catalog()
except Exception as e:
    st.error(f"Không truy cập được Neo4j: {e}")
    st.stop()

mode, matched_topics, matched_authors = route(question, topics, authors)
mode_labels = {
    "semantic": "Semantic Paper Search",
    "cross_topic": "Cross-topic reasoning",
    "trend": "Research trends",
    "author_path": "Author collaboration path",
    "paper_citation": "Direct citation between named papers",
    "author_year": "Author publications by year",
    "compare_trends": "Compare publication trends",
    "community_bridge": "Cross-community collaboration (Louvain + CO_AUTHOR)",
}
if mode == "semantic":
    semantic_labels = {
        "authors": "Author lookup (Semantic retrieval + Neo4j)",
        "shared_authors": "Shared-author analysis (Semantic retrieval + Graph reasoning)",
        "citations": "Citation analysis (Semantic retrieval + Graph reasoning)",
        "summary": "Semantic research synthesis (Vector retrieval + Qwen)",
    }
    intent_label = semantic_labels[semantic_intent(question)]
else:
    intent_label = mode_labels[mode]
st.write("**Detected intent:**", intent_label)

# Explicit fallback, only when the question lacks enough exact graph entities.
topic_a = topic_b = topic_one = author_a = author_b = None
if mode in ("cross_topic", "compare_trends"):
    st.caption("Tên Topic không được tự suy đoán. Hãy xác nhận hai Topic trong Neo4j.")
    fmt_t = {t["id"]: t["name"] for t in topics}
    ids_t = list(fmt_t)
    if len(ids_t) < 2:
        st.error("Cần ít nhất 2 Topic trong dữ liệu.")
        st.stop()
    default_a = matched_topics[0]["id"] if matched_topics else None
    default_b = matched_topics[1]["id"] if len(matched_topics) > 1 else None
    c1, c2 = st.columns(2)
    with c1:
        topic_a = st.selectbox("Topic A", [None] + ids_t, index=([None] + ids_t).index(default_a), format_func=lambda i: fmt_t[i] if i is not None else "-- Chọn Topic A --")
    with c2:
        topic_b = st.selectbox("Topic B", [None] + ids_t, index=([None] + ids_t).index(default_b), format_func=lambda i: fmt_t[i] if i is not None else "-- Chọn Topic B --")
elif mode == "trend":
    fmt_t = {t["id"]: t["name"] for t in topics}
    ids_t = list(fmt_t)
    selected = matched_topics[0]["id"] if matched_topics else None
    choices = [None] + ids_t
    topic_one = st.selectbox("Topic cần phân tích", choices, index=choices.index(selected), format_func=lambda i: fmt_t[i] if i is not None else "-- Chọn Topic --")
elif mode in ("author_path", "author_year"):
    fmt_a = {a["id"]: a["name"] for a in authors}
    ids_a = list(fmt_a)
    if len(ids_a) < 2:
        st.error("Chưa đủ Author trong Neo4j.")
        st.stop()
    name_counts = defaultdict(int)
    for person in authors: name_counts[norm(person['name'])] += 1
    ambiguous_names = {norm(x['name']) for x in matched_authors if name_counts[norm(x['name'])] > 1}
    if ambiguous_names:
        st.warning('Tên tác giả không duy nhất: ' + ', '.join(sorted(ambiguous_names)) +
                   '. Hãy chọn đúng OpenAlex ID; hệ thống không tự đoán danh tính.')
    default_a = (matched_authors[0]['id'] if matched_authors and
                 norm(matched_authors[0]['name']) not in ambiguous_names else None)
    default_b = (matched_authors[1]['id'] if len(matched_authors)>1 and
                 norm(matched_authors[1]['name']) not in ambiguous_names else None)
    c1, c2 = st.columns(2)
    with c1:
        author_a = st.selectbox("Author A", [None] + ids_a, index=([None] + ids_a).index(default_a), format_func=lambda i: (f"{fmt_a[i]} | {i.rsplit('/',1)[-1]}" if i is not None else "-- Chọn Author A --"))
    if mode == 'author_path':
        with c2:
            author_b = st.selectbox("Author B", [None] + ids_a, index=([None] + ids_a).index(default_b), format_func=lambda i: (f"{fmt_a[i]} | {i.rsplit('/',1)[-1]}" if i is not None else "-- Chọn Author B --"))
elif mode == "semantic":
    top_k = st.slider("Top-k papers", min_value=2, max_value=5, value=3)
    st.caption("Vector search → lấy 12–20 ứng viên → ưu tiên tiêu đề/abstract khớp chủ đề. Câu hỏi tiếng Anh thường cho embedding tốt hơn.")

explain_with_qwen = (st.checkbox(
    "Qwen nhận xét ý nghĩa kết quả (tùy chọn, chạy chậm hơn)", value=False,
    help="Đáp án dữ kiện vẫn được lấy từ Neo4j/Python; phần Qwen chỉ bổ sung giải thích."
) if mode == "semantic" and semantic_intent(question) != "summary" else False)

year_min, year_max = year_limits(question)
if mode in ('trend','compare_trends','author_year'):
    st.caption(f"Khoảng năm đã nhận diện: {year_min or 'đầu corpus'} – {year_max or 'cuối corpus'}")
if not st.button("Run GraphRAG", type="primary", use_container_width=True):
    st.stop()
if not question.strip():
    st.warning("Nhập câu hỏi trước khi phân tích.")
    st.stop()

try:
    if mode == 'paper_citation':
        titles=extract_quoted_titles(question)
        if len(titles)!=2:
            st.warning('Cần nêu chính xác hai tên Paper trong dấu ngoặc kép.');st.stop()
        evidence, details=paper_citation_evidence(titles[0],titles[1])
    elif mode == 'author_year':
        if author_a is None:
            st.warning('Chọn đúng tác giả (OpenAlex ID) trước khi truy vấn.');st.stop()
        evidence,details=author_year_evidence({a['id']:a for a in authors}[author_a],year_min,year_max)
    elif mode == 'compare_trends':
        if topic_a is None or topic_b is None or topic_a==topic_b:
            st.warning('Chọn 2 Topic khác nhau.');st.stop()
        look={t['id']:t for t in topics}
        evidence,details=compare_trends_evidence(look[topic_a],look[topic_b],year_min,year_max)
    elif mode == "cross_topic":
        if topic_a is None or topic_b is None or topic_a == topic_b:
            st.warning("Chọn 2 Topic khác nhau.")
            st.stop()
        lookup = {t["id"]: t for t in topics}
        evidence, details = cross_topic(lookup[topic_a], lookup[topic_b])
    elif mode == "trend":
        if topic_one is None:
            st.warning("Chọn một Topic có trong Neo4j.")
            st.stop()
        lookup = {t["id"]: t for t in topics}
        evidence, details = trend_evidence(lookup[topic_one], year_min, year_max)
    elif mode == "author_path":
        if author_a is None or author_b is None or author_a == author_b:
            st.warning("Chọn 2 Author khác nhau.")
            st.stop()
        lookup = {a["id"]: a for a in authors}
        evidence, details = path_evidence(lookup[author_a], lookup[author_b])
    elif mode == "community_bridge":
        evidence, details = community_bridge_evidence()
    else:
        specific_paper = requested_paper_identity(question)
        if specific_paper is not None:
            with st.spinner("Đang tìm đúng bài báo và tác giả trong Neo4j..."):
                evidence, details = exact_paper_author_evidence(question, specific_paper)
            if evidence is None:
                if details:
                    st.warning("Có nhiều Paper khớp chính xác tên bài báo. "
                               "Hãy hỏi bằng OpenAlex ID để chọn đúng một bài.")
                    st.dataframe(pd.DataFrame(details)[["paper_id", "title", "year"]],
                                 hide_index=True, use_container_width=True)
                else:
                    st.warning("Không tìm thấy Paper có tiêu đề hoặc OpenAlex ID khớp "
                               "chính xác với câu hỏi. Chưa thể xác minh tác giả; "
                               "không thay bằng các bài báo gần giống từ Vector Search.")
                st.stop()
        else:
            with st.spinner("Embedding & Neo4j retrieval..."):
                evidence, details = semantic_evidence(question, top_k)
            if not details:
                st.warning('Không tìm được Paper đủ liên quan cho câu hỏi này. Chưa có cơ sở trả lời; hãy thử tên chủ đề tiếng Anh cụ thể hơn.')
                st.stop()
except Exception as e:
    st.error(f"Retrieval error: {e}")
    st.stop()

st.subheader("1. Verified evidence")
if evidence.get("entity_resolution") == "exact":
    st.success("Đã khớp chính xác Paper theo tiêu đề hoặc OpenAlex ID và truy vấn tác giả từ AUTHORED.")
st.code(evidence.get("query_path", "No path available"))
if mode == 'paper_citation':
    if evidence['resolved']:
        # Only the two explicitly requested entities are shown as evidence.
        # Never show vector-search neighbors P3, P4, ... for this intent.
        st.dataframe(pd.DataFrame([
            {'Reference': 'P1 (citing)', 'Paper': evidence['source']['title'],
             'OpenAlex ID': evidence['source']['id']},
            {'Reference': 'P2 (cited)', 'Paper': evidence['target']['title'],
             'OpenAlex ID': evidence['target']['id']},
        ]), hide_index=True, use_container_width=True)
        st.write('**Verified relation:**',
                 'P1 -[:CITES]-> P2' if evidence['cites'] else
                 'Không tìm thấy cạnh P1 -[:CITES]-> P2 trong corpus')
    else:
        st.warning('Không khớp duy nhất cả hai Paper. Hãy dùng tiêu đề chính xác từ Neo4j.')
elif mode == 'author_year':
    st.metric('Papers matching author and year', evidence['count'])
    if details:st.dataframe(pd.DataFrame(details),hide_index=True,use_container_width=True)
elif mode == 'compare_trends':
    if details:
        table=pd.DataFrame(details)
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.line_chart(table.set_index('year')[['topic_a','topic_b']])
elif mode == "cross_topic":
    x, y = st.columns(2)
    x.metric("Shared authors", evidence["shared_author_count"])
    y.metric("Shared papers", evidence["shared_paper_count"])
    st.dataframe(pd.DataFrame(evidence["top_shared_authors"]), use_container_width=True, hide_index=True)
    st.dataframe(pd.DataFrame(evidence["example_shared_papers"]), use_container_width=True, hide_index=True)
elif mode == "trend":
    st.metric("Papers with publication year", evidence["count_with_year"])
    if details:
        st.line_chart(pd.DataFrame(details).set_index("year")["papers"])
elif mode == "community_bridge":
    if evidence["available"]:
        st.metric("Cross-community coauthor pairs", evidence["cross_community_author_pairs"])
        st.caption("Toàn mạng CO_AUTHOR; community_id được tính từ Louvain. Không lọc Topic.")
        st.dataframe(pd.DataFrame(evidence["top_bridge_researchers"]), hide_index=True, use_container_width=True)
        st.subheader("Verified cross-community coauthor examples")
        st.dataframe(pd.DataFrame([{
            "Author A": link["author_a"], "Community A": link["community_a"],
            "Author B": link["author_b"], "Community B": link["community_b"],
            "Shared papers": len(link["shared_papers"]),
            "Evidence papers": "; ".join(x["title"] for x in link["shared_papers"]),
        } for link in evidence["sample_collaboration_links"]]), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có thuộc tính Louvain community_id. Chạy SNA trước khi phân tích cầu nối.")
elif mode == "author_path":
    if evidence["found"]:
        st.metric("Shortest-path hops", evidence["hops"])
        for i, step in enumerate(evidence["steps"], 1):
            st.write(f"**Hop {i}:** {step['from_author']} ↔ {step['to_author']}")
            if step["joint_papers"]:
                st.dataframe(pd.DataFrame(step["joint_papers"]), hide_index=True, use_container_width=True)
            else:
                st.warning("No joint Paper evidence for this projected coauthorship edge.")
    else:
        st.warning("Không tìm được đường đi trong phạm vi 13 hops.")
else:
    st.dataframe(pd.DataFrame([{
        "ref": p["reference"], "title": p["title"], "year": p["year"],
        "similarity": p["similarity"], "topic_match": p.get("lexical_relevance", 0),
        "authors": len(p["authors"]),
    } for p in details]), hide_index=True, use_container_width=True)
    st.caption("Search subject: " + evidence.get("retrieval_subject", question))
    if details and max((p.get("lexical_relevance", 0) for p in details), default=0) == 0:
        st.warning("Tên chủ đề chưa khớp với title/abstract của các Paper; cần kiểm tra độ liên quan trước khi tin câu trả lời.")
    st.write("**Verified shared authors:**", evidence["verified_shared_authors"])
    st.write("**Verified citations across top-k:**", evidence["verified_citations_between_retrieved_papers"])
    if details:
        with st.expander("Nguồn bài báo (OpenAlex)", expanded=False):
            for p in details:
                url = safe_paper_url(p.get("paper_id"))
                if url:
                    st.markdown(f"- **{p['reference']}** — [{p['title']}]({url}) ({p.get('year') or 'n.d.'})")
                else:
                    st.write(f"- {p['reference']} — {p['title']} (không có OpenAlex URL hợp lệ)")
    if semantic_intent(question) == "citations":
        edges = citation_details(evidence)
        if edges:
            st.success(f"Đã xác minh {len(edges)} cạnh CITES trong top-{len(details)} Paper.")
            for edge in edges:
                left, right = edge['citing'], edge['cited']
                st.markdown(f"**{paper_reference_link(left)}** → **{paper_reference_link(right)}** "
                            "(cạnh `CITES` trực tiếp)")
        else:
            st.info("Không có cạnh CITES trực tiếp trong những Paper được truy xuất. "
                    "Điều này không chứng minh toàn bộ corpus không có quan hệ trích dẫn.")

with st.expander("Evidence JSON (source of truth)"):
    st.json(evidence)

st.subheader("2. Verified answer / AI explanation")
if mode == 'paper_citation':
    if evidence['resolved']:
        result='có trích dẫn trực tiếp' if evidence['cites'] else 'không thấy cạnh trích dẫn trực tiếp trong corpus'
        st.markdown(f"**P1 → P2:** {result}.")
        st.caption('Câu trả lời chỉ dựa trên cạnh `CITES` giữa hai Paper được hỏi; '
                   'không dùng Paper liên quan do Vector Search trả về.')
    else:st.warning('Không thể kết luận khi hai Paper chưa được xác định duy nhất.')
elif mode == 'author_year':
    st.markdown(f"**{evidence['author']['name']}** có **{evidence['count']}** bài báo được ghi nhận trong khoảng {evidence['year_min']}–{evidence['year_max']}.")
    for p in details:
        st.markdown(f"- [{p['title']}]({safe_paper_url(p['paper_id'])}) ({p['year']})" if safe_paper_url(p['paper_id']) else f"- {p['title']} ({p['year']})")
elif mode == 'compare_trends':
    st.markdown('**Kết quả thống kê hai chủ đề trong cùng khoảng năm:**')
    for row in details:
        st.write(f"{row['year']}: {evidence['topics'][0]} = {row['topic_a']}; {evidence['topics'][1]} = {row['topic_b']} (tổng corpus {row['corpus_papers']})")
elif mode in ("author_path", "community_bridge"):
    st.markdown(verified_relational_answer(evidence))
    st.caption("Dữ kiện quan hệ lấy trực tiếp từ Cypher và Python; không cho LLM phủ nhận bằng chứng đã xác minh.")
elif mode == "semantic" and not details:
    st.warning("Vector Search không trả về Paper nào.")
else:
    direct_answer = verified_semantic_answer(question, evidence) if mode == "semantic" else None
    if direct_answer is not None:
        st.markdown(direct_answer)
        st.caption("Dữ kiện được xác minh bằng Neo4j/Python; không phụ thuộc vào Qwen.")
        if explain_with_qwen:
            st.markdown("**Nhận xét từ Qwen (không lặp dữ kiện; cần kiểm tra nội dung):**")
            try:
                st.write_stream(llm_explain_verified(question, evidence))
            except Exception as e:
                st.warning(f"Không tạo được phần giải thích Qwen: {e}")
    else:
        try:
            llm_evidence = compact_llm_evidence(evidence)
            answer = st.write_stream(llm_stream(question, llm_evidence))
            if mode == 'semantic':
                st.markdown(source_appendix(evidence))
            if mode == "semantic":
                valid_refs = {p["reference"] for p in details}
                used = set(re.findall(r"\[(P\d+)\]", str(answer)))
                invalid = used - valid_refs
                if invalid:
                    st.error("AI dùng mã nguồn không tồn tại: " + ", ".join(sorted(invalid)))
                elif used:
                    st.caption("Mã trích dẫn tồn tại; chưa xác minh đúng từng phát biểu.")
                else:
                    st.warning("AI không đưa mã [P#] vào câu trả lời.")
        except Exception as e:
            st.error(f"Ollama generation error: {e}")

st.caption("Routing = deterministic rules; Cypher parameters are bound. Relational answers are checked using Neo4j data, not LLM inference.")
