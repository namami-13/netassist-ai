"""CRUD and analytics queries for SQLite troubleshooting session history."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.database.db import DEFAULT_DB_PATH, init_db, managed_connection


class HistoryRepository:
    """Manages persistence and dashboard statistics for troubleshooting sessions."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def save_session(
        self,
        problem_description: str,
        predicted_category: str,
        confidence: float,
        possible_root_causes: list[dict[str, Any]],
        recommended_steps: list[dict[str, Any]],
        diagnostic_inputs: dict[str, Any] | None = None,
        feedback: str = "Pending",
    ) -> int:
        """Persist a completed troubleshooting session and return its row ID."""
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with managed_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO troubleshooting_sessions (
                    problem_description,
                    predicted_category,
                    confidence,
                    possible_root_causes,
                    recommended_steps,
                    diagnostic_inputs,
                    feedback,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    problem_description,
                    predicted_category,
                    float(confidence),
                    json.dumps(possible_root_causes),
                    json.dumps(recommended_steps),
                    json.dumps(diagnostic_inputs or {}),
                    feedback,
                    created_at,
                ),
            )
            return int(cursor.lastrowid)

    def update_feedback(self, session_id: int, feedback: str) -> None:
        """Update user feedback ('Helpful', 'Not Helpful', or 'Pending') for a session."""
        with managed_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE troubleshooting_sessions SET feedback = ? WHERE id = ?",
                (feedback, int(session_id)),
            )

    def list_sessions(
        self,
        search_query: str = "",
        category_filter: str = "All",
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Retrieve stored sessions ordered newest-first with optional filtering."""
        query = "SELECT * FROM troubleshooting_sessions WHERE 1=1"
        params: list[Any] = []

        if category_filter and category_filter != "All":
            query += " AND predicted_category = ?"
            params.append(category_filter)

        if search_query and search_query.strip():
            like_term = f"%{search_query.strip()}%"
            query += " AND (problem_description LIKE ? OR predicted_category LIKE ?)"
            params.extend([like_term, like_term])

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with managed_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()

        return [self._deserialize_row(row) for row in rows]

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        """Fetch a single session by ID."""
        with managed_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM troubleshooting_sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
        return self._deserialize_row(row) if row else None

    def delete_session(self, session_id: int) -> None:
        """Delete a single troubleshooting session by ID."""
        with managed_connection(self.db_path) as conn:
            conn.execute(
                "DELETE FROM troubleshooting_sessions WHERE id = ?",
                (int(session_id),),
            )

    def clear_all(self) -> None:
        """Delete all stored sessions."""
        with managed_connection(self.db_path) as conn:
            conn.execute("DELETE FROM troubleshooting_sessions")

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute real aggregate metrics from stored SQLite sessions."""
        with managed_connection(self.db_path) as conn:
            total_sessions = conn.execute(
                "SELECT COUNT(*) FROM troubleshooting_sessions"
            ).fetchone()[0]

            category_rows = conn.execute(
                """
                SELECT predicted_category, COUNT(*) AS cnt
                FROM troubleshooting_sessions
                GROUP BY predicted_category
                ORDER BY cnt DESC
                """
            ).fetchall()

            step_rows = conn.execute(
                "SELECT recommended_steps FROM troubleshooting_sessions"
            ).fetchall()

        total_recommendations = 0
        for row in step_rows:
            try:
                steps = json.loads(row["recommended_steps"])
                total_recommendations += len(steps)
            except (json.JSONDecodeError, TypeError):
                pass

        category_counts = {
            row["predicted_category"]: int(row["cnt"]) for row in category_rows
        }
        most_common_issue = (
            category_rows[0]["predicted_category"] if category_rows else "No Data Yet"
        )

        return {
            "total_sessions": int(total_sessions),
            "issues_analyzed": int(total_sessions),
            "most_common_issue": most_common_issue,
            "recommendations_generated": int(total_recommendations),
            "category_distribution": category_counts,
        }

    @staticmethod
    def _deserialize_row(row: Any) -> dict[str, Any]:
        """Convert a sqlite3.Row into a Python dict with parsed JSON fields."""
        return {
            "id": int(row["id"]),
            "problem_description": row["problem_description"],
            "predicted_category": row["predicted_category"],
            "confidence": float(row["confidence"]),
            "possible_root_causes": json.loads(row["possible_root_causes"]),
            "recommended_steps": json.loads(row["recommended_steps"]),
            "diagnostic_inputs": json.loads(row["diagnostic_inputs"]),
            "feedback": row["feedback"],
            "created_at": row["created_at"],
        }
