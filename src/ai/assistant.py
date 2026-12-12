"""Grounded AI Explanation Assistant for networking concepts and follow-up Q&A."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

from src.ai.recommendation_engine import RecommendationEngine
from src.ai.vectorizer import create_tfidf_vectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONCEPTS_PATH = PROJECT_ROOT / "data" / "network_concepts.json"


class NetworkExplanationAssistant:
    """
    Conversational assistant grounded strictly in NetAssist AI's knowledge base
    and networking concept library, with optional LLM API enhancement.
    """

    def __init__(
        self,
        concepts_path: str | Path = DEFAULT_CONCEPTS_PATH,
        recommendation_engine: RecommendationEngine | None = None,
    ) -> None:
        self.concepts_path = Path(concepts_path)
        self.concepts: list[dict[str, Any]] = json.loads(
            self.concepts_path.read_text(encoding="utf-8")
        )
        self.rec_engine = recommendation_engine or RecommendationEngine()

        concept_docs = [
            " ".join(
                [
                    c.get("title", ""),
                    c.get("layer", ""),
                    c.get("summary", ""),
                    c.get("why_it_matters", ""),
                    c.get("practical_example", ""),
                    " ".join(c.get("keywords", [])),
                ]
            )
            for c in self.concepts
        ]
        self._vectorizer = create_tfidf_vectorizer(max_features=2000, ngram_range=(1, 2))
        self._concept_matrix = self._vectorizer.fit_transform(concept_docs)

    def _retrieve_concepts(self, question: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Retrieve the most relevant concept entries via TF-IDF cosine similarity."""
        q_vec = self._vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self._concept_matrix).flatten()

        q_lower = question.lower()
        scored: list[tuple[int, float]] = []
        for idx, sim in enumerate(sims):
            kw_bonus = sum(
                0.15 for kw in self.concepts[idx].get("keywords", []) if kw in q_lower
            )
            scored.append((idx, float(sim) + kw_bonus))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [self.concepts[idx] for idx, score in scored[:top_k] if score > 0.03]

    def answer_question(
        self,
        question: str,
        session_context: dict[str, Any] | None = None,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
    ) -> dict[str, Any]:
        """
        Answer a follow-up networking question using KB + concept retrieval.

        If an OpenAI API key is provided (or OPENAI_API_KEY is set), optionally enhances
        conversational phrasing while grounding all technical claims in retrieved sources
        and forbidding fabricated live network verification.
        """
        if not question or not question.strip():
            return {
                "answer": "Please enter a networking or troubleshooting question.",
                "sources": [],
                "mode": "local-kb",
            }

        matched_concepts = self._retrieve_concepts(question, top_k=2)
        matched_kb = self.rec_engine.recommend(question, top_k=2)

        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if resolved_key:
            llm_response = self._try_llm_answer(
                question=question,
                concepts=matched_concepts,
                kb_items=matched_kb,
                session_context=session_context,
                api_key=resolved_key,
                model_name=model_name,
            )
            if llm_response:
                return {
                    "answer": llm_response,
                    "sources": [c["title"] for c in matched_concepts]
                    + [k.title for k in matched_kb],
                    "mode": "llm-enhanced",
                }

        return {
            "answer": self._build_grounded_answer(
                question=question,
                concepts=matched_concepts,
                kb_items=matched_kb,
                session_context=session_context,
            ),
            "sources": [c["title"] for c in matched_concepts]
            + [k.title for k in matched_kb],
            "mode": "local-kb",
        }

    def _build_grounded_answer(
        self,
        question: str,
        concepts: list[dict[str, Any]],
        kb_items: list[Any],
        session_context: dict[str, Any] | None,
    ) -> str:
        """Synthesize a clear, non-fabricated explanation from local KB and concepts."""
        q_lower = question.lower()
        sections: list[str] = []

        # Specific high-clarity comparisons asked frequently by learners
        if "tcp" in q_lower and "udp" in q_lower:
            sections.append(
                "**TCP vs. UDP (Transport Layer Comparison):**\n"
                "- **TCP (Transmission Control Protocol)** is connection-oriented: it uses a 3-way handshake "
                "(`SYN`, `SYN-ACK`, `ACK`), retransmits lost packets, and guarantees ordered delivery. Used by HTTPS (443), SSH (22), and RDP (3389).\n"
                "- **UDP (User Datagram Protocol)** is connectionless: it sends datagrams immediately with low overhead and no built-in retransmission. "
                "Used by DNS queries (53), DHCP (67/68), VoIP, and WireGuard VPN."
            )
        elif "layer 2" in q_lower and "layer 3" in q_lower:
            sections.append(
                "**Layer 2 (Data Link) vs. Layer 3 (Network):**\n"
                "- **Layer 2 (Switching):** Delivers Ethernet frames within the *same local subnet/VLAN* using **MAC addresses**.\n"
                "- **Layer 3 (Routing):** Forwards IP packets *across different subnets/networks* using **IP addresses** and routing tables (default gateways)."
            )
        elif "gateway" in q_lower and ("internet" in q_lower or "google" in q_lower):
            sections.append(
                "**Why Your Gateway May Be Reachable While the Internet Is Unavailable:**\n"
                "Reaching your default gateway proves your local Layer 1/Layer 2 link and local subnet IP are working. "
                "Internet failure beyond the gateway usually stems from one of three unverified possibilities:\n"
                "1. **DNS failure:** `ping 8.8.8.8` works, but domain names fail to resolve.\n"
                "2. **Upstream routing / NAT issue:** The router lacks a valid WAN link, default route (`0.0.0.0/0`), or NAT translation.\n"
                "3. **Firewall / Proxy policy:** Outbound web ports (80/443) are blocked even though local ICMP ping is permitted.\n\n"
                "*Note: I have not tested your live connection—run `ping 8.8.8.8`, `nslookup google.com`, and `tracert 8.8.8.8` to verify.*"
            )

        if concepts:
            primary = concepts[0]
            sections.append(
                f"**{primary['title']} ({primary['layer']}):**\n"
                f"{primary['summary']}\n\n"
                f"- **Why it matters:** {primary['why_it_matters']}\n"
                f"- **Practical example:** {primary['practical_example']}"
            )

        if kb_items and (not sections or kb_items[0].similarity_score >= 0.15):
            top_kb = kb_items[0]
            sections.append(
                f"**Relevant Troubleshooting Procedure — {top_kb.title} (`{top_kb.category}`):**\n"
                f"- **Possible cause:** {top_kb.possible_root_cause}\n"
                f"- **Diagnostic check:** {top_kb.diagnostic_check}\n"
                f"- **Recommended step:** {top_kb.recommended_next_step}"
            )

        if session_context and session_context.get("predicted_category"):
            sections.append(
                f"**Active Session Context:** Your current analysis points toward **`{session_context['predicted_category']}`** "
                f"(confidence `{session_context.get('confidence', 0):.0%}`). Use the recommended diagnostic checks above to confirm."
            )

        if not sections:
            return (
                "I could not find an exact match in the local knowledge base for that phrasing. "
                "Try asking about DNS, DHCP, NAT, VLANs, Routing, Switching, Firewalls, VPNs, "
                "or TCP vs. UDP—and remember to verify any network hypothesis locally with `ping`, `nslookup`, or `tracert`."
            )

        return "\n\n".join(sections)

    def _try_llm_answer(
        self,
        question: str,
        concepts: list[dict[str, Any]],
        kb_items: list[Any],
        session_context: dict[str, Any] | None,
        api_key: str,
        model_name: str,
    ) -> str | None:
        """Optional OpenAI enhancement grounded strictly in local KB context."""
        try:
            from openai import OpenAI  # type: ignore

            context_payload = {
                "concepts": concepts,
                "knowledge_base": [
                    {
                        "title": item.title,
                        "category": item.category,
                        "possible_root_cause": item.possible_root_cause,
                        "diagnostic_check": item.diagnostic_check,
                        "recommended_next_step": item.recommended_next_step,
                        "explanation": item.explanation,
                    }
                    for item in kb_items
                ],
                "active_session": session_context or {},
            }

            system_prompt = (
                "You are NetAssist AI, a helpful NOC engineering assistant. "
                "Use ONLY the provided knowledge base and concept context to explain networking concepts "
                "and troubleshooting procedures clearly. Never invent diagnostic results, never claim to have "
                "run live commands or verified a user's network connection, and present root causes as possibilities."
            )

            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.2,
                max_tokens=450,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"Context:\n{json.dumps(context_payload, indent=2)}\n\nQuestion: {question}",
                    },
                ],
            )
            content = resp.choices[0].message.content
            return content.strip() if content else None
        except Exception:
            # Gracefully fall back to local grounded KB synthesis on any API/network error.
            return None
