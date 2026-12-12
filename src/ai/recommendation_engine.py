"""Knowledge base retrieval and TF-IDF + cosine similarity recommendation engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.ai.vectorizer import create_tfidf_vectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "troubleshooting_knowledge.json"


@dataclass
class Recommendation:
    """Structured troubleshooting recommendation returned by the engine."""

    id: str
    title: str
    category: str
    kb_category: str
    possible_root_cause: str
    diagnostic_check: str
    expected_result: str
    recommended_next_step: str
    explanation: str
    similarity_score: float


class RecommendationEngine:
    """Retrieves relevant NOC troubleshooting procedures using TF-IDF and cosine similarity."""

    def __init__(self, kb_path: str | Path = DEFAULT_KB_PATH) -> None:
        self.kb_path = Path(kb_path)
        self.articles: list[dict[str, Any]] = json.loads(
            self.kb_path.read_text(encoding="utf-8")
        )
        self._corpus = [self._build_article_text(article) for article in self.articles]
        self._vectorizer = create_tfidf_vectorizer(max_features=4000, ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(self._corpus)

    @staticmethod
    def _build_article_text(article: dict[str, Any]) -> str:
        """Combine searchable article fields into a single document string."""
        return " ".join(
            [
                article.get("title", ""),
                article.get("category", ""),
                article.get("kb_category", ""),
                article.get("symptoms", ""),
                article.get("possible_root_cause", ""),
                article.get("diagnostic_check", ""),
                article.get("recommended_next_step", ""),
                article.get("explanation", ""),
            ]
        )

    def recommend(
        self,
        problem_text: str,
        predicted_category: str | None = None,
        diagnostic_summary: str = "",
        top_k: int = 3,
    ) -> list[Recommendation]:
        """Rank KB articles by cosine similarity with a mild category alignment boost."""
        if not problem_text or not problem_text.strip():
            return []

        combined_query = f"{problem_text} {diagnostic_summary}".strip()
        query_vec = self._vectorizer.transform([combined_query])
        similarities = cosine_similarity(query_vec, self._matrix).flatten()

        scored_indices: list[tuple[int, float]] = []
        for idx, base_score in enumerate(similarities):
            article_cat = self.articles[idx].get("category", "")
            # Apply a gentle boost when the ML-predicted category matches the article category,
            # while still letting strong cross-category symptom matches surface.
            category_bonus = 0.12 if (predicted_category and article_cat == predicted_category) else 0.0
            final_score = float(np.clip(base_score + category_bonus, 0.0, 1.0))
            scored_indices.append((idx, final_score))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[Recommendation] = []
        for idx, score in scored_indices[:top_k]:
            art = self.articles[idx]
            results.append(
                Recommendation(
                    id=art["id"],
                    title=art["title"],
                    category=art["category"],
                    kb_category=art.get("kb_category", art["category"]),
                    possible_root_cause=art["possible_root_cause"],
                    diagnostic_check=art["diagnostic_check"],
                    expected_result=art["expected_result"],
                    recommended_next_step=art["recommended_next_step"],
                    explanation=art["explanation"],
                    similarity_score=round(score, 4),
                )
            )
        return results

    def list_kb_categories(self) -> list[str]:
        """Return sorted unique Knowledge Base display categories."""
        return sorted({art.get("kb_category", "General") for art in self.articles})

    def search_articles(
        self,
        query: str = "",
        kb_category: str = "All",
    ) -> list[dict[str, Any]]:
        """Filter knowledge base articles by category and optional text similarity search."""
        filtered = [
            art
            for art in self.articles
            if kb_category == "All" or art.get("kb_category") == kb_category
        ]
        if not query or not query.strip():
            return filtered

        q_lower = query.strip().lower()
        query_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self._matrix).flatten()
        score_by_id = {
            self.articles[i]["id"]: float(sims[i]) for i in range(len(self.articles))
        }

        ranked = []
        for art in filtered:
            haystack = self._build_article_text(art).lower()
            keyword_hit = 0.25 if q_lower in haystack else 0.0
            total_score = score_by_id.get(art["id"], 0.0) + keyword_hit
            if total_score > 0.02:
                ranked.append((art, total_score))

        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return [pair[0] for pair in ranked]
