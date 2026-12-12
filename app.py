"""NetAssist AI — Intelligent Network Troubleshooting Assistant entry point."""

from __future__ import annotations

import streamlit as st

from pages.history import render_history
from pages.knowledge_base import render_knowledge_base
from pages.network_concepts import render_network_concepts
from pages.overview import render_overview
from pages.settings import render_settings
from pages.troubleshooter import render_troubleshooter
from src.utils.helpers import (
    APP_VERSION,
    LOGO_PATH,
    get_assistant,
    get_engine,
    get_history_repo,
    load_css,
)

st.set_page_config(
    page_title="NetAssist AI — Network Troubleshooting Assistant",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

NAV_ITEMS = [
    ("Overview", "📊"),
    ("AI Troubleshooter", "🧠"),
    ("Network Knowledge Base", "📚"),
    ("Troubleshooting History", "🕒"),
    ("Network Concepts", "🎓"),
    ("Settings", "⚙️"),
]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"

engine = get_engine()
assistant = get_assistant(engine)
history_repo = get_history_repo()

with st.sidebar:
    brand_col1, brand_col2 = st.columns([1, 2.8])
    with brand_col1:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=46)
    with brand_col2:
        st.markdown(
            "<div style='padding-top:2px;'>"
            "<div style='font-size:1.18rem;font-weight:700;color:#F8FAFC;line-height:1.2;'>NetAssist AI</div>"
            "<div style='font-size:0.75rem;color:#94A3B8;'>NOC Support Intelligence</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    for page_name, icon in NAV_ITEMS:
        is_active = st.session_state["nav_page"] == page_name
        if st.button(
            f"{icon}  {page_name}",
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = page_name
            st.rerun()

    st.markdown("---")
    metrics = engine.classifier.load_evaluation_metrics()
    active_model = metrics.get("selected_model", "Logistic Regression")
    st.markdown(
        f"""
        <div class="na-sidebar-footer">
            <div style="margin-bottom:0.45rem;">
                <span class="na-status-dot"></span>
                <strong style="color:#F8FAFC;">AI Engine Online</strong>
            </div>
            <div style="color:#94A3B8;font-size:0.78rem;margin-bottom:0.35rem;">
                Model: {active_model}<br/>
                App Version: {APP_VERSION}
            </div>
            <div style="border-top:1px solid rgba(148,163,184,0.16);padding-top:0.45rem;margin-top:0.45rem;">
                <div style="font-weight:600;color:#E2E8F0;">NOC Engineer</div>
                <div style="font-size:0.74rem;color:#94A3B8;">Support Workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

current_page = st.session_state["nav_page"]

if current_page == "Overview":
    render_overview(engine, history_repo)
elif current_page == "AI Troubleshooter":
    render_troubleshooter(engine, assistant, history_repo)
elif current_page == "Network Knowledge Base":
    render_knowledge_base(engine)
elif current_page == "Troubleshooting History":
    render_history(history_repo)
elif current_page == "Network Concepts":
    render_network_concepts()
elif current_page == "Settings":
    render_settings(engine, history_repo)
