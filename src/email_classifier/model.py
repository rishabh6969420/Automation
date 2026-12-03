"""Scikit-learn TF-IDF email classification model, evaluation, and explainability."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .data import CATEGORIES, RawEmail, compose_email_text, get_training_dataframe

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "email_classifier.joblib"


@dataclass(frozen=True)
class ClassificationPrediction:
    """Prediction output for a single email."""

    category: str
    confidence: float
    probabilities: dict[str, float]
    top_keywords: list[str]


@dataclass
class EvaluationMetrics:
    """Validation metrics computed during model training."""

    accuracy: float
    cv_accuracy_mean: float
    cv_accuracy_std: float
    classification_report: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str]
    train_size: int
    test_size: int
    top_features_by_class: dict[str, list[str]] = field(default_factory=dict)


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


class EmailClassifierModel:
    """Wrapper around the Scikit-learn TF-IDF email classifier."""

    def __init__(self, pipeline: Pipeline | None = None, metrics: EvaluationMetrics | None = None):
        self.pipeline: Pipeline = pipeline if pipeline is not None else build_pipeline()
        self.metrics: EvaluationMetrics | None = metrics
        self.is_trained: bool = pipeline is not None and hasattr(pipeline.named_steps["clf"], "classes_")

    def train(
        self,
        df: pd.DataFrame | None = None,
        extra_records: Iterable[RawEmail] | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> EvaluationMetrics:
        """Train the TF-IDF classifier, evaluate on a stratified split, and refit on full data."""
        dataset = df.copy() if df is not None else get_training_dataframe(extra_records=extra_records)
        if dataset.empty:
            raise ValueError("Training dataset cannot be empty.")

        X = dataset["text"].astype(str)
        y = dataset["category"].astype(str)
        labels = [c for c in CATEGORIES if c in set(y)]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        eval_pipeline = build_pipeline()
        eval_pipeline.fit(X_train, y_train)
        y_pred = eval_pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        report = classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="accuracy")

        # Refit final production pipeline on all available labeled data.
        self.pipeline = build_pipeline()
        self.pipeline.fit(X, y)
        self.is_trained = True

        self.metrics = EvaluationMetrics(
            accuracy=acc,
            cv_accuracy_mean=float(np.mean(cv_scores)),
            cv_accuracy_std=float(np.std(cv_scores)),
            classification_report=report,
            confusion_matrix=cm,
            labels=labels,
            train_size=len(X_train),
            test_size=len(X_test),
            top_features_by_class=self._extract_class_top_features(top_n=8),
        )
        return self.metrics

    def predict(self, subject: str, body: str, sender: str = "") -> ClassificationPrediction:
        """Classify a single email and return category, confidence, probabilities, and keywords."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() or load() first.")

        combined = compose_email_text(subject=subject, body=body, sender=sender)
        if not combined:
            uniform = {cat: 1.0 / len(CATEGORIES) for cat in CATEGORIES}
            return ClassificationPrediction(
                category="Personal",
                confidence=0.25,
                probabilities=uniform,
                top_keywords=[],
            )

        probs = self.pipeline.predict_proba([combined])[0]
        classes = list(self.pipeline.named_steps["clf"].classes_)
        prob_map = {cls: float(prob) for cls, prob in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        best_category = classes[best_idx]
        confidence = float(probs[best_idx])

        top_keywords = self._explain_prediction(combined, best_idx, top_n=5)
        return ClassificationPrediction(
            category=best_category,
            confidence=confidence,
            probabilities=prob_map,
            top_keywords=top_keywords,
        )

    def _explain_prediction(self, text: str, class_idx: int, top_n: int = 5) -> list[str]:
        """Extract the highest-contributing TF-IDF terms for the predicted class."""
        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]

        vec = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        coef = clf.coef_[class_idx]

        nonzero_indices = vec.nonzero()[1]
        if len(nonzero_indices) == 0:
            return []

        contributions = [
            (feature_names[i], float(vec[0, i] * coef[i])) for i in nonzero_indices
        ]
        contributions.sort(key=lambda item: item[1], reverse=True)
        positive_terms = [term for term, score in contributions if score > 0][:top_n]
        if positive_terms:
            return positive_terms
        return [term for term, _ in contributions[:top_n]]

    def _extract_class_top_features(self, top_n: int = 8) -> dict[str, list[str]]:
        """Return the top learned TF-IDF features per category."""
        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        feature_names = vectorizer.get_feature_names_out()
        classes = list(clf.classes_)

        top_features: dict[str, list[str]] = {}
        for idx, cls in enumerate(classes):
            top_indices = np.argsort(clf.coef_[idx])[::-1][:top_n]
            top_features[cls] = [str(feature_names[i]) for i in top_indices]
        return top_features

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Persist trained pipeline and evaluation metrics to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pipeline": self.pipeline, "metrics": self.metrics}
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> EmailClassifierModel:
        """Load a persisted classifier from disk."""
        source = Path(path)
        payload = joblib.load(source)
        return cls(pipeline=payload["pipeline"], metrics=payload.get("metrics"))

    @classmethod
    def load_or_train(cls, path: Path | str = DEFAULT_MODEL_PATH) -> EmailClassifierModel:
        """Load persisted model if available, otherwise train and save a new one."""
        source = Path(path)
        if source.exists():
            try:
                return cls.load(source)
            except Exception:
                pass
        model = cls()
        model.train()
        model.save(source)
        return model
