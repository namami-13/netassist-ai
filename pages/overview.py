"""Overview Dashboard page for NetAssist AI."""

from __future__ import annotations

from datetime import datetime

import plotly.express as px
import streamlit as st

from src.ai.engine import NetAssistEngine
from src.database.history import HistoryRepository
from src.utils.helpers import EXAMPLE_PROBLEMS, escape_html


def render_overview(engine: NetAssistEngine, history_repo: HistoryRepository) -> None:
    """Render the NOC Overview Dashboard backed by real SQLite session statistics."""
    stats = history_repo.get_dashboard_stats()
    recent_sessions = history_repo.list_sessions(limit=5)
    today_label = datetime.now().strftime("%A, %B %d, %Y")

    # Header inside frosted hero glass banner
    st.markdown('<div class="na-hero-glass">', unsafe_allow_html=True)
    h_col1, h_col2 = st.columns([3.2, 1.2])
    with h_col1:
        st.markdown(
            '<div class="na-page-title">NOC Operations Overview</div>'
            '<div class="na-page-subtitle">'
            "Welcome to NetAssist AI — Intelligent Network Issue Classification, "
            f"Root Cause Analysis & Troubleshooting Workbench &nbsp;|&nbsp; {today_label}"
            "</div>",
            unsafe_allow_html=True,
        )
    with h_col2:
        st.write("")
        if st.button("+ New Troubleshooting", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "AI Troubleshooter"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Statistics Cards (strictly derived from stored SQLite records)
    c1, c2, c3, c4 = st.columns(4)
    stat_cards = [
        (
            c1,
            "na-stat-cyan",
            "Total Troubleshooting Sessions",
            str(stats["total_sessions"]),
            "Stored in SQLite history",
        ),
        (
            c2,
            "na-stat-violet",
            "Issues Analyzed",
            str(stats["issues_analyzed"]),
            "NLP + diagnostic runs",
        ),
        (
            c3,
            "na-stat-emerald",
            "Most Common Issue",
            escape_html(stats["most_common_issue"]),
            "Top predicted category",
        ),
        (
            c4,
            "na-stat-rose",
            "Recommendations Generated",
            str(stats["recommendations_generated"]),
            "KB procedures retrieved",
        ),
    ]
    for col, variant_cls, label, value, sub in stat_cards:
        with col:
            st.markdown(
                f"""
                <div class="na-stat-card {variant_cls}">
                    <div class="na-stat-label">{label}</div>
                    <div class="na-stat-value">{value}</div>
                    <div class="na-stat-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # Main Dashboard Sections
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown("#### Network Issue Category Distribution")
        dist = stats["category_distribution"]
        if dist:
            fig = px.pie(
                names=list(dist.keys()),
                values=list(dist.values()),
                hole=0.52,
                color_discrete_sequence=[
                    "#38BDF8",
                    "#A855F7",
                    "#10B981",
                    "#F472B6",
                    "#F59E0B",
                    "#6366F1",
                    "#2DD4BF",
                    "#FB7185",
                ],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0", size=12),
                margin=dict(t=15, b=15, l=10, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22),
                height=340,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No troubleshooting sessions have been recorded yet. "
                "Run your first analysis in **AI Troubleshooter** to populate live session charts."
            )
            kb_counts: dict[str, int] = {}
            for art in engine.recommendation_engine.articles:
                cat = art.get("category", "Other")
                kb_counts[cat] = kb_counts.get(cat, 0) + 1
            kb_fig = px.bar(
                x=list(kb_counts.keys()),
                y=list(kb_counts.values()),
                labels={"x": "Category", "y": "Knowledge Base Articles"},
                title="Available Knowledge Base Coverage (Static Reference)",
                color=list(kb_counts.keys()),
                color_discrete_sequence=[
                    "#38BDF8",
                    "#A855F7",
                    "#10B981",
                    "#F472B6",
                    "#F59E0B",
                    "#6366F1",
                    "#2DD4BF",
                    "#FB7185",
                ],
            )
            kb_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0", size=11),
                showlegend=False,
                margin=dict(t=40, b=20, l=10, r=10),
                height=280,
            )
            st.plotly_chart(kb_fig, use_container_width=True)

    with right_col:
        st.markdown("#### Recent Troubleshooting Sessions")
        if recent_sessions:
            for sess in recent_sessions:
                fb = sess["feedback"]
                badge_cls = (
                    "na-badge-ok"
                    if fb == "Helpful"
                    else "na-badge-crit"
                    if fb == "Not Helpful"
                    else "na-badge"
                )
                snippet = escape_html(sess["problem_description"][:95])
                if len(sess["problem_description"]) > 95:
                    snippet += "..."
                st.markdown(
                    f"""
                    <div class="na-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                            <span class="na-badge na-badge-violet">{escape_html(sess['predicted_category'])}</span>
                            <span class="na-badge {badge_cls}">{escape_html(fb)}</span>
                        </div>
                        <div style="font-size:0.9rem;color:#F8FAFC;margin-bottom:0.25rem;">{snippet}</div>
                        <div style="font-size:0.78rem;color:#94A3B8;">
                            {escape_html(sess['created_at'])} &nbsp;•&nbsp; Confidence: {sess['confidence']:.0%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="na-card">
                    <div style="color:#CBD5E1;font-size:0.92rem;">
                        No recent sessions stored in SQLite yet. Click <strong>+ New Troubleshooting</strong>
                        or pick a common scenario below to start.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("#### Common Network Problems — Quick Launch")
    q_cols = st.columns(2)
    for idx, prompt in enumerate(EXAMPLE_PROBLEMS[:6]):
        with q_cols[idx % 2]:
            if st.button(f"⚡ {prompt}", key=f"overview_quick_{idx}", use_container_width=True):
                st.session_state["problem_input"] = prompt
                st.session_state["nav_page"] = "AI Troubleshooter"
                st.rerun()
