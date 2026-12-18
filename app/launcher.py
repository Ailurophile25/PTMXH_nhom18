"""Grouped navigation for the existing academic-research-graph Streamlit app.

Save as app/launcher.py and launch with:
    python -m streamlit run app/launcher.py

Does not modify the existing dashboard or page scripts.
"""
from pathlib import Path
import re
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PAGES_DIR = APP_DIR / "pages"


def normalize(name: str) -> str:
    """Strip Streamlit numeric page prefixes and normalize names."""
    name = re.sub(r"^\d+[_\- ]*", "", name)
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def page_file(name: str):
    """Find a single existing page by its display-name stem."""
    target = normalize(name)
    matches = [p for p in PAGES_DIR.glob("*.py")
               if p.is_file() and normalize(p.stem) == target]
    if len(matches) > 1:
        st.error(f"Multiple files found for {name}: {[p.name for p in matches]}")
        st.stop()
    return matches[0] if matches else None


def add_page(target_list, filename, label, icon):
    found = page_file(filename)
    if found is not None:
        # Paths to st.Page are relative to this script (app/launcher.py).
        target_list.append(st.Page(f"pages/{found.name}", title=label, icon=icon))
    else:
        st.sidebar.warning(f"Không tìm thấy trang: {filename}")


dashboard = [st.Page("main.py", title="Research Dashboard", icon="📊", default=True)]
analytics = []
add_page(analytics, "Graph Explorer", "Graph Explorer", "🕸️")
add_page(analytics, "Multi Hop Explorer", "Multi-hop Explorer", "🔗")
add_page(analytics, "Cross Topic Analysis", "Cross-topic Analysis", "🔀")
add_page(analytics, "Bridge Researcher Explorer", "Bridge Researcher Explorer", "🌉")

assistant = []
add_page(assistant, "Automatic GraphRAG Analyst", "GraphRAG Research Assistant", "🤖")

# Old AI versions remain in app/pages for development/history, but are not
# registered in the production sidebar. No toggle is shown.

sections = {"Tổng quan": dashboard}
if analytics:
    sections["Khám phá và phân tích mạng"] = analytics
if assistant:
    sections["Trợ lý AI"] = assistant

st.navigation(sections, position="sidebar").run()
