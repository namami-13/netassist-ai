"""Reusable end-to-end NetAssist AI troubleshooting prediction and report engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from src.ai.classifier import NetworkIssueClassifier, PredictionResult
from src.ai.recommendation_engine import Recommendation, RecommendationEngine
from src.troubleshooting.diagnostic_analyzer import (
    DiagnosticAnalysis,
    analyze_diagnostics,
)
from src.troubleshooting.root_cause import RootCauseHypothesis, generate_root_causes


@dataclass
class TroubleshootingReport:
    """Complete structured output from an AI troubleshooting analysis run."""

    problem_description: str
    prediction: PredictionResult
    diagnostics: DiagnosticAnalysis
    root_causes: list[RootCauseHypothesis]
    recommendations: list[Recommendation]
    generated_at: str

    def to_markdown(self) -> str:
        """Render a clean, downloadable NOC troubleshooting report in Markdown."""
        lines = [
            "# NetAssist AI — Troubleshooting Report",
            f"**Generated:** {self.generated_at}",
            "",
            "## 1. Reported Problem",
            self.problem_description,
            "",
            "## 2. AI Classification",
            f"- **Predicted Category:** `{self.prediction.category}`",
            f"- **Model Confidence:** `{self.prediction.confidence:.1%}`",
            "",
            "## 3. Possible Root Causes (Hypotheses — Verify Before Acting)",
        ]
        for idx, cause in enumerate(self.root_causes, start=1):
            lines.append(f"{idx}. **{cause.title}** — {cause.rationale} *({cause.confidence_note})*")

        if self.diagnostics.has_inputs():
            lines.extend(["", "## 4. Diagnostic Input Observations"])
            for finding in self.diagnostics.findings:
                lines.append(
                    f"- **[{finding.severity.upper()}] {finding.field_name} — {finding.signal}:** "
                    f"{finding.observation} *Next action:* {finding.next_action}"
                )

        lines.extend(["", "## 5. Recommended Troubleshooting Steps"])
        for idx, rec in enumerate(self.recommendations, start=1):
            lines.extend(
                [
                    f"### Step {idx}: {rec.title} (`{rec.category}` | Similarity: `{rec.similarity_score:.1%}`)",
                    f"- **Possible Root Cause:** {rec.possible_root_cause}",
                    f"- **Diagnostic Check:** {rec.diagnostic_check}",
                    f"- **Expected Result:** {rec.expected_result}",
                    f"- **Recommended Next Step:** {rec.recommended_next_step}",
                    f"- **Explanation:** {rec.explanation}",
                    "",
                ]
            )
        lines.append(
            "_Disclaimer: NetAssist AI analyzes user-provided text and diagnostics only; "
            "it does not execute live network scans or claim confirmed connectivity._"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into JSON-friendly dictionaries."""
        return {
            "problem_description": self.problem_description,
            "prediction": asdict(self.prediction),
            "diagnostics": asdict(self.diagnostics),
            "root_causes": [asdict(rc) for rc in self.root_causes],
            "recommendations": [asdict(rec) for rec in self.recommendations],
            "generated_at": self.generated_at,
        }


class NetAssistEngine:
    """Facade combining classification, diagnostics, root causes, and recommendations."""

    def __init__(
        self,
        classifier: NetworkIssueClassifier | None = None,
        recommendation_engine: RecommendationEngine | None = None,
    ) -> None:
        self.classifier = classifier or NetworkIssueClassifier()
        self.recommendation_engine = recommendation_engine or RecommendationEngine()

    def analyze(
        self,
        problem_description: str,
        ip_address: str = "",
        default_gateway: str = "",
        dns_server: str = "",
        ping_result: str = "",
        traceroute_result: str = "",
        nslookup_result: str = "",
        vpn_status: str = "Not Used",
        top_k: int = 3,
    ) -> TroubleshootingReport:
        """Run full NLP classification, passive diagnostic analysis, and KB retrieval."""
        prediction = self.classifier.predict(problem_description)

        diagnostics = analyze_diagnostics(
            ip_address=ip_address,
            default_gateway=default_gateway,
            dns_server=dns_server,
            ping_result=ping_result,
            traceroute_result=traceroute_result,
            nslookup_result=nslookup_result,
            vpn_status=vpn_status,
        )

        # If diagnostics strongly indicate an explicit condition (e.g., APIPA 169.254.x.x),
        # keep ML prediction intact while passing diagnostic hints to root causes & retrieval.
        effective_category = prediction.category
        if prediction.confidence < 0.45 and diagnostics.category_hints:
            effective_category = diagnostics.category_hints[0]

        root_causes = generate_root_causes(
            predicted_category=effective_category,
            problem_text=problem_description,
            diagnostics=diagnostics,
        )

        recommendations = self.recommendation_engine.recommend(
            problem_text=problem_description,
            predicted_category=effective_category,
            diagnostic_summary=diagnostics.summary_text,
            top_k=top_k,
        )

        return TroubleshootingReport(
            problem_description=problem_description.strip(),
            prediction=prediction,
            diagnostics=diagnostics,
            root_causes=root_causes,
            recommendations=recommendations,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
