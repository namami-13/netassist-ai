"""Network Concepts learning reference page."""

from __future__ import annotations

import streamlit as st

from src.utils.helpers import escape_html, load_network_concepts


def render_network_concepts() -> None:
    """Render interactive cards for core networking concepts."""
    st.markdown(
        '<div class="na-hero-glass">'
        '<div class="na-page-title">Network Concepts Reference</div>'
        '<div class="na-page-subtitle">'
        "Essential networking fundamentals with clear NOC explanations and practical troubleshooting examples."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    concepts = load_network_concepts()
    filter_q = st.text_input(
        "Filter Concepts",
        placeholder="Filter by concept (e.g., OSI, DNS, VLAN, NAT, Firewall)...",
    )
    if filter_q.strip():
        q = filter_q.strip().lower()
        concepts = [
            c
            for c in concepts
            if q in c["title"].lower()
            or q in c["summary"].lower()
            or any(q in kw for kw in c.get("keywords", []))
        ]

    cols = st.columns(2, gap="medium")
    for idx, concept in enumerate(concepts):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="na-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                        <span style="font-size:1.1rem;font-weight:700;color:#F8FAFC;">
                            {escape_html(concept['title'])}
                        </span>
                        <span class="na-badge na-badge-violet">{escape_html(concept['layer'])}</span>
                    </div>
                    <div class="na-field-body">{escape_html(concept['summary'])}</div>
                    <div class="na-field-label">Why It Matters in Troubleshooting</div>
                    <div class="na-field-body">{escape_html(concept['why_it_matters'])}</div>
                    <div class="na-field-label">Practical Example</div>
                    <div class="na-field-body">{escape_html(concept['practical_example'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
