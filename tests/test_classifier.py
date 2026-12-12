"""Unit and realistic scenario tests for the NetAssist AI classifier and diagnostics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.ai.classifier import NetworkIssueClassifier, train_and_evaluate
from src.ai.engine import NetAssistEngine
from src.database.history import HistoryRepository
from src.troubleshooting.diagnostic_analyzer import analyze_diagnostics


class TestNetworkClassifier(unittest.TestCase):
    """Validate ML training metrics, leak-free evaluation, and realistic scenario predictions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier = NetworkIssueClassifier()
        cls.engine = NetAssistEngine(classifier=cls.classifier)

    def test_evaluation_metrics_present_and_reasonable(self) -> None:
        metrics = self.classifier.load_evaluation_metrics()
        self.assertIn("models", metrics)
        self.assertIn("Logistic Regression", metrics["models"])
        self.assertIn("Multinomial Naive Bayes", metrics["models"])
        selected = metrics["selected_model"]
        self.assertGreaterEqual(metrics["models"][selected]["accuracy"], 0.75)

    def test_realistic_scenarios(self) -> None:
        cases = [
            (
                "My computer can ping the default gateway, but I cannot access the internet.",
                {"Routing Issue", "DNS Issue"},
            ),
            ("Domain name cannot be resolved and nslookup fails.", {"DNS Issue"}),
            ("Device is not receiving an IP address from DHCP server.", {"DHCP Issue"}),
            ("Corporate VPN connection fails during handshake.", {"VPN Issue"}),
            ("Device cannot communicate across VLANs between switch ports.", {"VLAN Issue"}),
            ("Application traffic on port 8443 is denied by a firewall.", {"Firewall Issue"}),
            ("Users report high latency and 15 percent packet loss.", {"Performance Issue"}),
            ("Network cable unplugged and cannot ping local gateway.", {"Connectivity Issue"}),
        ]
        for prompt, expected_categories in cases:
            result = self.classifier.predict(prompt)
            self.assertIn(
                result.category,
                expected_categories,
                msg=f"Prompt '{prompt}' predicted '{result.category}', expected one of {expected_categories}",
            )
            self.assertGreater(result.confidence, 0.0)
            self.assertLessEqual(result.confidence, 1.0)

    def test_empty_input_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.classifier.predict("   ")

    def test_diagnostic_analyzer_detects_apipa_and_traceroute_break(self) -> None:
        analysis = analyze_diagnostics(
            ip_address="169.254.44.12",
            traceroute_result="Stops after hop 1 with * * *",
            nslookup_result="DNS request timed out",
        )
        self.assertTrue(analysis.has_inputs())
        self.assertIn("DHCP Issue", analysis.category_hints)
        self.assertIn("Routing Issue", analysis.category_hints)
        self.assertIn("DNS Issue", analysis.category_hints)

    def test_end_to_end_engine_and_sqlite_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = HistoryRepository(db_path=Path(tmpdir) / "test_history.db")
            report = self.engine.analyze(
                problem_description="Domain name cannot be resolved when opening websites.",
                nslookup_result="DNS request timed out",
            )
            self.assertEqual(report.prediction.category, "DNS Issue")
            self.assertGreater(len(report.root_causes), 0)
            self.assertTrue(
                all("possible" in rc.title.lower() for rc in report.root_causes),
                "Root causes must be framed as possibilities, not confirmed diagnoses.",
            )
            md = report.to_markdown()
            self.assertIn("NetAssist AI — Troubleshooting Report", md)

            sid = repo.save_session(
                problem_description=report.problem_description,
                predicted_category=report.prediction.category,
                confidence=report.prediction.confidence,
                possible_root_causes=[
                    {"title": rc.title, "rationale": rc.rationale}
                    for rc in report.root_causes
                ],
                recommended_steps=[
                    {"title": rec.title, "category": rec.category}
                    for rec in report.recommendations
                ],
            )
            repo.update_feedback(sid, "Helpful")
            stats = repo.get_dashboard_stats()
            self.assertEqual(stats["total_sessions"], 1)
            self.assertEqual(stats["most_common_issue"], "DNS Issue")
            stored = repo.get_session(sid)
            self.assertIsNotNone(stored)
            self.assertEqual(stored["feedback"], "Helpful")

    def test_retrain_into_temp_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary = train_and_evaluate(
                model_path=tmp / "clf.pkl",
                vectorizer_path=tmp / "vec.pkl",
                metrics_path=tmp / "metrics.json",
            )
            self.assertTrue((tmp / "clf.pkl").exists())
            self.assertTrue((tmp / "vec.pkl").exists())
            self.assertTrue((tmp / "metrics.json").exists())
            self.assertEqual(summary["train_rows"] + summary["test_rows"], summary["dataset_rows"])


if __name__ == "__main__":
    unittest.main()
