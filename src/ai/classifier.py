"""Network issue classification training, evaluation, and inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.ai.vectorizer import (
    create_tfidf_vectorizer,
    load_vectorizer,
    save_vectorizer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "network_issues.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "classifier.pkl"
DEFAULT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "evaluation_metrics.json"


@dataclass
class PredictionResult:
    """Structured classification output for a network issue description."""

    category: str
    confidence: float
    probabilities: dict[str, float]


def _evaluate_model(
    model: Any,
    x_test_vec: Any,
    y_test: pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    """Compute held-out evaluation metrics without touching training data."""
    y_pred = model.predict(x_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            4,
        ),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "classification_report": report,
    }


def train_and_evaluate(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    vectorizer_path: str | Path = DEFAULT_VECTORIZER_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train Logistic Regression and Multinomial Naive Bayes classifiers using TF-IDF.

    TF-IDF is fit strictly on the training split to prevent data leakage into the test set.
    The stronger classifier by macro F1 (tie-broken by accuracy, then Logistic Regression)
    is persisted for production inference.
    """
    df = pd.read_csv(dataset_path).dropna(subset=["problem_description", "category"])
    df = df.drop_duplicates(subset=["problem_description"]).reset_index(drop=True)

    x_train, x_test, y_train, y_test = train_test_split(
        df["problem_description"],
        df["category"],
        test_size=test_size,
        stratify=df["category"],
        random_state=random_state,
    )

    vectorizer = create_tfidf_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    labels = sorted(df["category"].unique().tolist())

    candidates: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            C=2.0,
            max_iter=1000,
            random_state=random_state,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    }

    comparison: dict[str, dict[str, Any]] = {}
    for name, clf in candidates.items():
        clf.fit(x_train_vec, y_train)
        comparison[name] = _evaluate_model(clf, x_test_vec, y_test, labels)

    best_name = max(
        comparison,
        key=lambda name: (
            comparison[name]["f1_macro"],
            comparison[name]["accuracy"],
            1 if name == "Logistic Regression" else 0,
        ),
    )
    best_model = candidates[best_name]

    model_target = Path(model_path)
    model_target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_target)
    save_vectorizer(vectorizer, vectorizer_path)

    summary: dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "selected_model": best_name,
        "models": comparison,
    }

    metrics_target = Path(metrics_path)
    metrics_target.parent.mkdir(parents=True, exist_ok=True)
    metrics_target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class NetworkIssueClassifier:
    """Reusable inference wrapper around the trained TF-IDF + classifier pipeline."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        vectorizer_path: str | Path = DEFAULT_VECTORIZER_PATH,
        metrics_path: str | Path = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.metrics_path = Path(metrics_path)

        if not self.model_path.exists() or not self.vectorizer_path.exists():
            train_and_evaluate(
                model_path=self.model_path,
                vectorizer_path=self.vectorizer_path,
                metrics_path=self.metrics_path,
            )

        self.model = joblib.load(self.model_path)
        self.vectorizer = load_vectorizer(self.vectorizer_path)

    def predict(self, problem_text: str) -> PredictionResult:
        """Predict the most likely network issue category and per-class confidence."""
        if not problem_text or not problem_text.strip():
            raise ValueError("Problem description must not be empty.")

        features = self.vectorizer.transform([problem_text])
        predicted_category = str(self.model.predict(features)[0])

        if hasattr(self.model, "predict_proba"):
            raw_probs = self.model.predict_proba(features)[0]
            classes = [str(c) for c in self.model.classes_]
            probabilities = {
                cls: round(float(prob), 4)
                for cls, prob in sorted(
                    zip(classes, raw_probs),
                    key=lambda item: item[1],
                    reverse=True,
                )
            }
            confidence = float(np.max(raw_probs))
        else:
            probabilities = {predicted_category: 1.0}
            confidence = 1.0

        return PredictionResult(
            category=predicted_category,
            confidence=round(confidence, 4),
            probabilities=probabilities,
        )

    def load_evaluation_metrics(self) -> dict[str, Any]:
        """Return saved training & evaluation metrics if present."""
        if self.metrics_path.exists():
            return json.loads(self.metrics_path.read_text(encoding="utf-8"))
        return {}


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Dataset rows: {results['dataset_rows']} (train={results['train_rows']}, test={results['test_rows']})")
    print(f"TF-IDF vocabulary size: {results['vocabulary_size']}")
    print(f"Selected production model: {results['selected_model']}")
    for model_name, metrics in results["models"].items():
        print(
            f"  - {model_name}: accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision_weighted']:.4f}, "
            f"recall={metrics['recall_weighted']:.4f}, "
            f"f1_weighted={metrics['f1_weighted']:.4f}, "
            f"f1_macro={metrics['f1_macro']:.4f}"
        )
