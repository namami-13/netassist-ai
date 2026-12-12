"""Searchable Network Knowledge Base page."""

from __future__ import annotations

import streamlit as st

from src.ai.engine import NetAssistEngine
from src.utils.helpers import escape_html


def render_knowledge_base(engine: NetAssistEngine) -> None:
    """Render searchable and filterable NOC troubleshooting articles."""
    st.markdown(
        '<div class="na-hero-glass">'
        '<div class="na-page-title">Network Knowledge Base</div>'
        '<div class="na-page-subtitle">'
        "Curated NOC troubleshooting guides covering DNS, DHCP, Routing, Switching, "
        "VLANs, VPNs, Firewalls, and Connectivity."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    f_col1, f_col2 = st.columns([2.2, 1.0])
    with f_col1:
        search_q = st.text_input(
            "Search Knowledge Base",
            placeholder="Search by symptom, command (nslookup, traceroute, 169.254), or protocol...",
        )
    with f_col2:
        categories = ["All"] + engine.recommendation_engine.list_kb_categories()
        selected_cat = st.selectbox("Category Filter", categories)

    articles = engine.recommendation_engine.search_articles(
        query=search_q,
        kb_category=selected_cat,
    )

    st.caption(f"Showing {len(articles)} troubleshooting article(s)")

    if not articles:
        st.info("No matching articles found. Try clearing your search filter.")
        return

    for art in articles:
        with st.expander(f"[{art['kb_category']}] {art['title']} ({art['id']})", expanded=False):
            st.markdown(
                f"""
                <div style="margin-bottom:0.5rem;">
                    <span class="na-badge">{escape_html(art['kb_category'])}</span>
                    <span class="na-badge na-badge-violet" style="margin-left:0.35rem;">{escape_html(art['category'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"**Possible Root Cause:** {art['possible_root_cause']}")
            st.markdown(f"**Diagnostic Check:** {art['diagnostic_check']}")
            st.markdown(f"**Expected Result:** {art['expected_result']}")
            st.markdown(f"**Recommended Next Step:** {art['recommended_next_step']}")
            st.markdown(f"**Technical Explanation:** {art['explanation']}")
