"""Shared UI and data-loading helpers for NetAssist AI."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.ai.assistant import NetworkExplanationAssistant
from src.ai.engine import NetAssistEngine
from src.database.history import HistoryRepository

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STYLES_PATH = PROJECT_ROOT / "assets" / "styles.css"
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"
CONCEPTS_PATH = PROJECT_ROOT / "data" / "network_concepts.json"
APP_VERSION = "v1.0.0"

EXAMPLE_PROBLEMS: list[str] = [
    "My computer can ping the default gateway, but I cannot access Google.",
    "DNS resolution is failing across all browsers with NXDOMAIN.",
    "My DHCP server is not assigning an IP address and Windows shows 169.254.x.x.",
    "I am unable to connect to the corporate VPN from home.",
    "I cannot communicate with another device in my VLAN across two switches.",
    "The firewall is blocking my application on TCP port 8443 while ping works.",
    "My internet connection is very slow with high latency and packet loss.",
]


def load_css() -> None:
    """Inject custom SaaS styling into the Streamlit page."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def escape_html(value: str) -> str:
    """Safely escape user or model strings before rendering inside HTML cards."""
    return html.escape(str(value), quote=True)


@st.cache_resource
def get_engine() -> NetAssistEngine:
    """Initialize and cache the ML classifier and recommendation engine once."""
    return NetAssistEngine()


@st.cache_resource
def get_assistant(_engine: NetAssistEngine) -> NetworkExplanationAssistant:
    """Initialize and cache the KB-grounded explanation assistant."""
    return NetworkExplanationAssistant(
        recommendation_engine=_engine.recommendation_engine
    )


@st.cache_resource
def get_history_repo() -> HistoryRepository:
    """Initialize and cache the SQLite history repository."""
    return HistoryRepository()


@st.cache_data
def load_network_concepts() -> list[dict[str, Any]]:
    """Load curated networking concept guides from JSON."""
    return json.loads(CONCEPTS_PATH.read_text(encoding="utf-8"))
