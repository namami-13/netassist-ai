"""Unit tests for the TF-IDF cosine similarity recommendation engine and assistant."""

from __future__ import annotations

import unittest

from src.ai.assistant import NetworkExplanationAssistant
from src.ai.recommendation_engine import RecommendationEngine


class TestRecommendationEngine(unittest.TestCase):
    """Validate knowledge base retrieval, filtering, and grounded Q&A assistant."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RecommendationEngine()
        cls.assistant = NetworkExplanationAssistant(recommendation_engine=cls.engine)

    def test_recommend_returns_complete_structured_fields(self) -> None:
        recs = self.engine.recommend(
            problem_text="I can ping the gateway but cannot open any website by domain name",
            predicted_category="DNS Issue",
            top_k=3,
        )
        self.assertEqual(len(recs), 3)
        top = recs[0]
        self.assertEqual(top.category, "DNS Issue")
        self.assertTrue(top.possible_root_cause)
        self.assertTrue(top.diagnostic_check)
        self.assertTrue(top.expected_result)
        self.assertTrue(top.recommended_next_step)
        self.assertTrue(top.explanation)
        self.assertGreater(top.similarity_score, 0.0)

    def test_recommend_dhcp_apipa_surfaces_dhcp_article(self) -> None:
        recs = self.engine.recommend(
            problem_text="Device gets 169.254 self-assigned IP address instead of DHCP lease",
            predicted_category="DHCP Issue",
            top_k=2,
        )
        self.assertTrue(any(r.category == "DHCP Issue" for r in recs))

    def test_kb_search_and_category_filter(self) -> None:
        vpn_articles = self.engine.search_articles(kb_category="VPN")
        self.assertGreaterEqual(len(vpn_articles), 2)
        self.assertTrue(all(a["kb_category"] == "VPN" for a in vpn_articles))

        dns_hits = self.engine.search_articles(query="nxdomain", kb_category="DNS")
        self.assertGreaterEqual(len(dns_hits), 1)

    def test_explanation_assistant_answers_core_questions_without_fabricating(self) -> None:
        q1 = self.assistant.answer_question("What is the difference between TCP and UDP?")
        self.assertIn("TCP", q1["answer"])
        self.assertIn("UDP", q1["answer"])

        q2 = self.assistant.answer_question(
            "Why is my gateway reachable but the internet unavailable?"
        )
        self.assertIn("DNS", q2["answer"])
        self.assertIn("have not tested", q2["answer"])

        q3 = self.assistant.answer_question("What is the difference between Layer 2 and Layer 3?")
        self.assertIn("Layer 2", q3["answer"])
        self.assertIn("Layer 3", q3["answer"])


if __name__ == "__main__":
    unittest.main()
