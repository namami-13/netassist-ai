"""AI Troubleshooter workspace & grounded AI Explanation Assistant."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ai.assistant import NetworkExplanationAssistant
from src.ai.engine import NetAssistEngine, TroubleshootingReport
from src.database.history import HistoryRepository
from src.utils.helpers import EXAMPLE_PROBLEMS, escape_html


def _render_report_panel(
    report: TroubleshootingReport,
    history_repo: HistoryRepository,
    session_id: int | None,
) -> None:
    """Render AI prediction, diagnostic findings, root causes, and numbered steps."""
    pred = report.prediction
    st.markdown(
        f"""
        <div class="na-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="na-stat-label">AI Predicted Category</div>
                    <div style="font-size:1.45rem;font-weight:700;color:#F8FAFC;">
                        {escape_html(pred.category)}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div class="na-stat-label">Model Confidence</div>
                    <span class="na-badge na-badge-violet" style="font-size:0.95rem;padding:0.35rem 0.85rem;">
                        {pred.confidence:.1%}
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top category probabilities bar chart
    top_probs = list(pred.probabilities.items())[:4]
    prob_fig = px.bar(
        x=[round(p * 100, 1) for _, p in top_probs],
        y=[cat for cat, _ in top_probs],
        orientation="h",
        color=[cat for cat, _ in top_probs],
        labels={"x": "Probability (%)", "y": ""},
        color_discrete_sequence=["#38BDF8", "#818CF8", "#C084FC", "#34D399"],
    )
    prob_fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", size=11),
        showlegend=False,
        yaxis=dict(autorange="reversed"),
        xaxis=dict(range=[0, 100]),
        margin=dict(t=8, b=8, l=8, r=12),
        height=175,
    )
    st.plotly_chart(prob_fig, use_container_width=True)

    # Diagnostic observations (if user entered diagnostic fields)
    if report.diagnostics.has_inputs():
        st.markdown("##### Diagnostic Input Analysis")
        for finding in report.diagnostics.findings:
            badge_cls = (
                "na-badge-crit"
                if finding.severity == "critical"
                else "na-badge-warn"
                if finding.severity == "warning"
                else "na-badge"
            )
            st.markdown(
                f"""
                <div class="na-card">
                    <span class="na-badge {badge_cls}">{escape_html(finding.severity.upper())}</span>
                    <strong style="margin-left:0.45rem;color:#F8FAFC;">
                        {escape_html(finding.field_name)}: {escape_html(finding.signal)}
                    </strong>
                    <div class="na-field-body" style="margin-top:0.35rem;">{escape_html(finding.observation)}</div>
                    <div class="na-field-label">Suggested Verification</div>
                    <div class="na-field-body">{escape_html(finding.next_action)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Possible Root Causes (Hypotheses)
    st.markdown("##### Possible Root Causes (Verify Before Acting)")
    for idx, cause in enumerate(report.root_causes, start=1):
        st.markdown(
            f"""
            <div class="na-card" style="padding:0.85rem 1.05rem;">
                <div style="font-weight:600;color:#F8FAFC;">{idx}. {escape_html(cause.title)}</div>
                <div class="na-field-body" style="margin-top:0.2rem;">{escape_html(cause.rationale)}</div>
                <div style="font-size:0.75rem;color:#94A3B8;margin-top:0.25rem;">{escape_html(cause.confidence_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Recommended Troubleshooting Steps (Numbered Cards)
    st.markdown("##### Recommended Troubleshooting Procedures")
    for idx, rec in enumerate(report.recommendations, start=1):
        st.markdown(
            f"""
            <div class="na-card">
                <div class="na-step-header">
                    <div>
                        <span class="na-step-num">{idx}</span>
                        <span class="na-step-title">{escape_html(rec.title)}</span>
                    </div>
                    <span class="na-badge">{escape_html(rec.category)} • {rec.similarity_score:.0%} match</span>
                </div>
                <div class="na-field-label">Problem Category</div>
                <div class="na-field-body">{escape_html(rec.category)}</div>
                <div class="na-field-label">Possible Root Cause</div>
                <div class="na-field-body">{escape_html(rec.possible_root_cause)}</div>
                <div class="na-field-label">Diagnostic Check</div>
                <div class="na-field-body">{escape_html(rec.diagnostic_check)}</div>
                <div class="na-field-label">Expected Result</div>
                <div class="na-field-body">{escape_html(rec.expected_result)}</div>
                <div class="na-field-label">Recommended Next Step</div>
                <div class="na-field-body">{escape_html(rec.recommended_next_step)}</div>
                <div class="na-field-label">Explanation</div>
                <div class="na-field-body">{escape_html(rec.explanation)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Session Feedback & Export Report
    fb_col1, fb_col2, dl_col = st.columns([1, 1, 1.4])
    if session_id is not None:
        with fb_col1:
            if st.button("👍 Helpful", key=f"fb_ok_{session_id}", use_container_width=True):
                history_repo.update_feedback(session_id, "Helpful")
                st.success("Feedback saved: Helpful")
        with fb_col2:
            if st.button("👎 Not Helpful", key=f"fb_no_{session_id}", use_container_width=True):
                history_repo.update_feedback(session_id, "Not Helpful")
                st.warning("Feedback saved: Not Helpful")
    with dl_col:
        st.download_button(
            label="⬇ Download Report (.md)",
            data=report.to_markdown(),
            file_name="netassist_troubleshooting_report.md",
            mime="text/markdown",
            use_container_width=True,
        )


def render_troubleshooter(
    engine: NetAssistEngine,
    assistant: NetworkExplanationAssistant,
    history_repo: HistoryRepository,
) -> None:
    """Render the main AI Troubleshooter workspace and follow-up Assistant."""
    st.markdown(
        '<div class="na-hero-glass">'
        '<div class="na-page-title">AI Network Troubleshooter</div>'
        '<div class="na-page-subtitle">'
        "Describe your connectivity issue in natural language and optionally supply diagnostic outputs "
        "for contextual NOC root cause hypotheses and step-by-step procedures."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if "problem_input" not in st.session_state:
        st.session_state["problem_input"] = ""

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        st.markdown("#### 1. Describe the Network Problem")
        problem_text = st.text_area(
            "Problem Description",
            key="problem_input",
            height=130,
            placeholder="e.g., My computer can ping the default gateway, but I cannot access Google.",
            label_visibility="collapsed",
        )

        st.markdown("**Example Problem Suggestions:**")
        ex_cols = st.columns(2)
        for idx, ex in enumerate(EXAMPLE_PROBLEMS):
            with ex_cols[idx % 2]:
                short_label = ex if len(ex) <= 44 else ex[:41] + "..."
                if st.button(short_label, key=f"ex_btn_{idx}", use_container_width=True):
                    st.session_state["problem_input"] = ex
                    st.rerun()

        st.write("")
        st.markdown("#### 2. Diagnostic Information (Optional)")
        with st.expander("Enter manual diagnostic results (passive analysis only)", expanded=True):
            d1, d2 = st.columns(2)
            with d1:
                ip_addr = st.text_input("IP Address", placeholder="e.g., 192.168.1.45 or 169.254.12.5")
                dns_srv = st.text_input("DNS Server", placeholder="e.g., 192.168.1.1 or 8.8.8.8")
            with d2:
                gateway = st.text_input("Default Gateway", placeholder="e.g., 192.168.1.1")
                vpn_status = st.selectbox(
                    "VPN Connection Status",
                    [
                        "Not Used",
                        "Connected - Healthy",
                        "Connected - No Internal Access",
                        "Connecting / Stuck",
                        "Disconnected / Failed",
                    ],
                )
            ping_res = st.text_input(
                "Ping Result",
                placeholder="e.g., Gateway reachable, ping 8.8.8.8 timed out / 180ms 15% packet loss",
            )
            trace_res = st.text_input(
                "Traceroute Result",
                placeholder="e.g., Stops after hop 1 (192.168.1.1) with * * *",
            )
            ns_res = st.text_input(
                "nslookup Result",
                placeholder="e.g., DNS request timed out / NXDOMAIN",
            )

        analyze_clicked = st.button(
            "🔍 Analyze Problem",
            type="primary",
            use_container_width=True,
        )

        if analyze_clicked:
            if not problem_text.strip():
                st.error("Please enter a network problem description before analyzing.")
            else:
                report = engine.analyze(
                    problem_description=problem_text,
                    ip_address=ip_addr,
                    default_gateway=gateway,
                    dns_server=dns_srv,
                    ping_result=ping_res,
                    traceroute_result=trace_res,
                    nslookup_result=ns_res,
                    vpn_status=vpn_status,
                )
                diag_inputs = {
                    "ip_address": ip_addr,
                    "default_gateway": gateway,
                    "dns_server": dns_srv,
                    "ping_result": ping_res,
                    "traceroute_result": trace_res,
                    "nslookup_result": ns_res,
                    "vpn_status": vpn_status,
                }
                session_id = history_repo.save_session(
                    problem_description=report.problem_description,
                    predicted_category=report.prediction.category,
                    confidence=report.prediction.confidence,
                    possible_root_causes=[
                        {"title": rc.title, "rationale": rc.rationale}
                        for rc in report.root_causes
                    ],
                    recommended_steps=[
                        {
                            "id": rec.id,
                            "title": rec.title,
                            "category": rec.category,
                            "possible_root_cause": rec.possible_root_cause,
                            "diagnostic_check": rec.diagnostic_check,
                            "expected_result": rec.expected_result,
                            "recommended_next_step": rec.recommended_next_step,
                            "explanation": rec.explanation,
                            "similarity_score": rec.similarity_score,
                        }
                        for rec in report.recommendations
                    ],
                    diagnostic_inputs=diag_inputs,
                )
                st.session_state["active_report"] = report
                st.session_state["active_session_id"] = session_id

    with right_col:
        st.markdown("#### 3. AI Diagnosis & Troubleshooting Plan")
        active_report: TroubleshootingReport | None = st.session_state.get("active_report")
        active_session_id: int | None = st.session_state.get("active_session_id")
        if active_report:
            _render_report_panel(active_report, history_repo, active_session_id)
        else:
            st.markdown(
                """
                <div class="na-card">
                    <div style="font-size:1rem;font-weight:600;color:#F8FAFC;margin-bottom:0.4rem;">
                        Ready to Analyze
                    </div>
                    <div class="na-field-body">
                        Enter a network problem on the left (or click an example) and press
                        <strong>Analyze Problem</strong>. NetAssist AI will classify the issue with
                        TF-IDF + Logistic Regression, inspect any supplied diagnostic values, list
                        possible root causes, and retrieve ranked NOC troubleshooting procedures.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Feature E: AI Explanation Assistant
    st.divider()
    st.markdown("#### 💬 AI Explanation Assistant (Follow-Up Q&A)")
    st.caption(
        "Ask networking or follow-up questions grounded in the NetAssist AI Knowledge Base. "
        "Optionally add an OpenAI API key in Settings for conversational phrasing."
    )

    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []

    sample_qs = [
        "What is DNS?",
        "Why is my gateway reachable but the internet unavailable?",
        "What is the difference between TCP and UDP?",
        "How does a firewall process traffic?",
        "What is the difference between Layer 2 and Layer 3?",
    ]
    q_cols = st.columns(len(sample_qs))
    selected_quick_q = None
    for idx, sq in enumerate(sample_qs):
        with q_cols[idx]:
            if st.button(sq, key=f"faq_btn_{idx}", use_container_width=True):
                selected_quick_q = sq

    user_q = st.chat_input("Ask a follow-up networking question...")
    prompt_to_answer = selected_quick_q or user_q

    if prompt_to_answer:
        active_rep = st.session_state.get("active_report")
        ctx = (
            {
                "predicted_category": active_rep.prediction.category,
                "confidence": active_rep.prediction.confidence,
            }
            if active_rep
            else None
        )
        res = assistant.answer_question(
            question=prompt_to_answer,
            session_context=ctx,
            api_key=st.session_state.get("openai_api_key", ""),
        )
        st.session_state["assistant_messages"].append(
            {"role": "user", "content": prompt_to_answer}
        )
        st.session_state["assistant_messages"].append(
            {
                "role": "assistant",
                "content": res["answer"],
                "sources": res["sources"],
                "mode": res["mode"],
            }
        )

    for msg in st.session_state["assistant_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                st.caption(
                    f"Sources: {', '.join(msg['sources'])} • Mode: {msg.get('mode', 'local-kb')}"
                )
