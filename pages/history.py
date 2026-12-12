"""Troubleshooting Session History page backed by SQLite."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.database.history import HistoryRepository
from src.utils.helpers import escape_html


def render_history(history_repo: HistoryRepository) -> None:
    """Render searchable troubleshooting session history and detail viewer."""
    st.markdown(
        '<div class="na-hero-glass">'
        '<div class="na-page-title">Troubleshooting History</div>'
        '<div class="na-page-subtitle">'
        "Review past troubleshooting sessions, revisit recommended procedures, "
        "and update resolution feedback stored in SQLite."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    f_col1, f_col2 = st.columns([2.2, 1.0])
    with f_col1:
        search_q = st.text_input(
            "Search Sessions",
            placeholder="Search problem descriptions or categories...",
        )
    with f_col2:
        all_sessions = history_repo.list_sessions(limit=500)
        cat_options = ["All"] + sorted({s["predicted_category"] for s in all_sessions})
        cat_filter = st.selectbox("Filter by Category", cat_options)

    sessions = history_repo.list_sessions(
        search_query=search_q,
        category_filter=cat_filter,
        limit=200,
    )

    if not sessions:
        st.info("No matching troubleshooting sessions found in history yet.")
        return

    table_df = pd.DataFrame(
        [
            {
                "ID": s["id"],
                "Problem Description": s["problem_description"],
                "Predicted Category": s["predicted_category"],
                "Confidence": f"{s['confidence']:.1%}",
                "Date & Time": s["created_at"],
                "Feedback": s["feedback"],
            }
            for s in sessions
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.write("")
    st.markdown("#### Inspect a Previous Session")
    session_labels = {
        s["id"]: f"#{s['id']} | {s['predicted_category']} | {s['created_at']} — {s['problem_description'][:60]}"
        for s in sessions
    }
    selected_id = st.selectbox(
        "Select Session to Open",
        options=list(session_labels.keys()),
        format_func=lambda sid: session_labels[sid],
    )

    session = history_repo.get_session(selected_id)
    if not session:
        return

    st.markdown(
        f"""
        <div class="na-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <span class="na-badge na-badge-violet">{escape_html(session['predicted_category'])}</span>
                <span class="na-badge">{session['confidence']:.1%} confidence • {escape_html(session['created_at'])}</span>
            </div>
            <div class="na-field-label" style="margin-top:0.8rem;">Reported Problem</div>
            <div class="na-field-body">{escape_html(session['problem_description'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if session["possible_root_causes"]:
        st.markdown("**Possible Root Causes:**")
        for idx, rc in enumerate(session["possible_root_causes"], start=1):
            st.markdown(f"{idx}. **{rc.get('title', '')}** — {rc.get('rationale', '')}")

    if session["recommended_steps"]:
        st.markdown("**Recommended Troubleshooting Steps:**")
        for idx, step in enumerate(session["recommended_steps"], start=1):
            with st.expander(f"Step {idx}: {step.get('title', 'Procedure')}", expanded=(idx == 1)):
                st.markdown(f"- **Category:** {step.get('category', '')}")
                st.markdown(f"- **Possible Root Cause:** {step.get('possible_root_cause', '')}")
                st.markdown(f"- **Diagnostic Check:** {step.get('diagnostic_check', '')}")
                st.markdown(f"- **Expected Result:** {step.get('expected_result', '')}")
                st.markdown(f"- **Recommended Next Step:** {step.get('recommended_next_step', '')}")
                st.markdown(f"- **Explanation:** {step.get('explanation', '')}")

    act1, act2, act3 = st.columns([1, 1, 1])
    with act1:
        if st.button("Mark Helpful", key=f"hist_ok_{selected_id}", use_container_width=True):
            history_repo.update_feedback(selected_id, "Helpful")
            st.rerun()
    with act2:
        if st.button("Mark Not Helpful", key=f"hist_no_{selected_id}", use_container_width=True):
            history_repo.update_feedback(selected_id, "Not Helpful")
            st.rerun()
    with act3:
        if st.button("Delete Session", key=f"hist_del_{selected_id}", use_container_width=True):
            history_repo.delete_session(selected_id)
            st.rerun()
