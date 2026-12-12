"""Settings, Model Evaluation Metrics, and Data Management page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ai.classifier import train_and_evaluate
from src.ai.engine import NetAssistEngine
from src.database.history import HistoryRepository


def render_settings(engine: NetAssistEngine, history_repo: HistoryRepository) -> None:
    """Render ML evaluation metrics, optional LLM API settings, and maintenance controls."""
    st.markdown(
        '<div class="na-hero-glass">'
        '<div class="na-page-title">Settings & Model Evaluation</div>'
        '<div class="na-page-subtitle">'
        "Inspect held-out classifier evaluation metrics, configure optional LLM phrasing, "
        "and manage local model or SQLite artifacts."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # 1. Held-out Model Evaluation Dashboard
    st.markdown("#### Classifier Evaluation (Held-Out Test Split)")
    metrics_data = engine.classifier.load_evaluation_metrics()
    if metrics_data:
        st.caption(
            f"Dataset: {metrics_data['dataset_rows']} unique samples "
            f"(Train: {metrics_data['train_rows']} | Held-Out Test: {metrics_data['test_rows']}) • "
            f"TF-IDF Vocabulary: {metrics_data['vocabulary_size']} terms • "
            f"Active Production Model: **{metrics_data['selected_model']}**"
        )

        rows = []
        for model_name, m in metrics_data["models"].items():
            rows.append(
                {
                    "Model": model_name,
                    "Accuracy": f"{m['accuracy']:.2%}",
                    "Precision (Weighted)": f"{m['precision_weighted']:.2%}",
                    "Recall (Weighted)": f"{m['recall_weighted']:.2%}",
                    "F1-Score (Weighted)": f"{m['f1_weighted']:.2%}",
                    "F1-Score (Macro)": f"{m['f1_macro']:.2%}",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        selected_name = metrics_data["selected_model"]
        selected_metrics = metrics_data["models"][selected_name]
        cm = selected_metrics["confusion_matrix"]
        labels = selected_metrics["labels"]

        cm_fig = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Purples",
            labels=dict(x="Predicted Category", y="True Category", color="Count"),
            title=f"Confusion Matrix — {selected_name} (Held-Out Test Set)",
        )
        cm_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", size=11),
            height=460,
        )
        st.plotly_chart(cm_fig, use_container_width=True)
    else:
        st.warning("No evaluation metrics file found. Click Retrain Model below to generate metrics.")

    st.divider()

    # 2. Optional LLM Configuration
    st.markdown("#### Optional LLM Conversational Enhancement")
    st.caption(
        "By default, the AI Explanation Assistant runs 100% locally using TF-IDF retrieval over "
        "the NetAssist AI Knowledge Base. Optionally enter an OpenAI API key (stored in memory for this session only) "
        "to enrich conversational explanations."
    )
    api_key = st.text_input(
        "OpenAI API Key (Optional, session-only)",
        type="password",
        value=st.session_state.get("openai_api_key", ""),
        placeholder="sk-...",
    )
    st.session_state["openai_api_key"] = api_key

    st.divider()

    # 3. Maintenance Actions
    st.markdown("#### Maintenance Controls")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        if st.button("🔄 Retrain & Re-Evaluate Classifier", use_container_width=True):
            with st.spinner("Training TF-IDF + Logistic Regression & Naive Bayes..."):
                train_and_evaluate()
                st.cache_resource.clear()
            st.success("Models retrained and evaluated cleanly.")
            st.rerun()
    with m_col2:
        if st.button("🗑 Clear Troubleshooting History", use_container_width=True):
            history_repo.clear_all()
            st.warning("All stored SQLite troubleshooting sessions were cleared.")
            st.rerun()
