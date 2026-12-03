"""Automated tests for the AI-Powered Email Classifier."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier import (  # noqa: E402
    CATEGORIES,
    SAMPLE_EMAILS,
    EmailAnalyzer,
    EmailClassifierModel,
    assign_priority,
    get_training_dataframe,
    summarize_email,
)
from email_classifier.data import parse_raw_email  # noqa: E402
from email_classifier.priority import PRIORITY_LEVELS  # noqa: E402


@pytest.fixture(scope="module")
def trained_model() -> EmailClassifierModel:
    model = EmailClassifierModel()
    model.train()
    return model


def test_training_dataset_has_all_four_categories() -> None:
    df = get_training_dataframe()
    assert not df.empty
    assert set(df["category"].unique()) == set(CATEGORIES)
    counts = df["category"].value_counts()
    for category in CATEGORIES:
        assert counts[category] >= 20


def test_classifier_metrics_and_predictions(trained_model: EmailClassifierModel) -> None:
    assert trained_model.metrics is not None
    assert trained_model.metrics.accuracy >= 0.80
    assert trained_model.metrics.cv_accuracy_mean >= 0.80

    test_cases = [
        (
            "WIN A FREE $1,000 GIFT CARD NOW!",
            "rewards@promo-free.xyz",
            "Congratulations! Claim your free cash prize today by clicking the link and verifying your card.",
            "Spam",
        ),
        (
            "Security Alert: Password reset and unauthorized login",
            "security@bank.com",
            "We detected an unrecognized sign-in to your account. Reset your password immediately and review sessions.",
            "Important",
        ),
        (
            "CS 401 Midterm Exam and Homework Submission",
            "prof.smith@university.edu",
            "The midterm exam will take place in Lecture Hall B. Upload your assignment to Canvas before Friday.",
            "Academic",
        ),
        (
            "Dinner and movie night this Saturday?",
            "friend@gmail.com",
            "Hey! Want to grab Thai food and watch a movie at our apartment this Saturday evening?",
            "Personal",
        ),
    ]

    for subject, sender, body, expected in test_cases:
        pred = trained_model.predict(subject=subject, body=body, sender=sender)
        assert pred.category == expected
        assert 0.0 < pred.confidence <= 1.0
        assert pytest.approx(sum(pred.probabilities.values()), rel=1e-4) == 1.0
        assert len(pred.top_keywords) > 0


def test_model_save_and_load(tmp_path: Path, trained_model: EmailClassifierModel) -> None:
    model_file = tmp_path / "classifier.joblib"
    trained_model.save(model_file)
    assert model_file.exists()

    loaded = EmailClassifierModel.load(model_file)
    pred = loaded.predict(
        subject="Invoice overdue notice",
        body="Please submit payment within 48 hours to prevent suspension.",
        sender="billing@vendor.com",
    )
    assert pred.category == "Important"


def test_priority_assignment_rules() -> None:
    # Urgent clickbait spam must remain Low priority
    spam_prio = assign_priority(
        category="Spam",
        confidence=0.95,
        subject="URGENT! Claim your free prize immediately!",
        body="Act now before midnight!",
    )
    assert spam_prio.level == "Low"
    assert spam_prio.score <= 20

    # Security / outage important email should be Critical or High
    urgent_prio = assign_priority(
        category="Important",
        confidence=0.90,
        subject="URGENT Security Alert: Unauthorized login blocked",
        body="Action required today: reset your password and verify 2FA within 2 hours.",
    )
    assert urgent_prio.level in ("Critical", "High")
    assert urgent_prio.score >= 70

    # Casual personal email should be Low or Medium
    casual_prio = assign_priority(
        category="Personal",
        confidence=0.85,
        subject="Funny cat photos",
        body="Thought you would enjoy these pictures from the weekend.",
    )
    assert casual_prio.level in ("Low", "Medium")


def test_summarizer_extracts_concise_summary_and_actions() -> None:
    subject = "Project Proposal Deadline"
    body = (
        "Thank you for sharing the initial draft of the architecture document. "
        "Please update the budget table and submit the final PDF by Friday at 5:00 PM. "
        "We also scheduled a review call next Monday morning. "
        "Let me know if you need access to the shared folder."
    )
    summary, actions = summarize_email(subject=subject, body=body, max_sentences=2)
    assert summary
    assert len(summary) < len(body)
    assert len(actions) >= 1
    assert any("submit" in item.lower() or "friday" in item.lower() for item in actions)

    empty_summary, empty_actions = summarize_email(subject="Hello", body="")
    assert empty_summary == "Hello"
    assert empty_actions == []


def test_parse_raw_email_and_analyzer_batch(trained_model: EmailClassifierModel) -> None:
    raw = (
        "From: prof.lee@university.edu\n"
        "Subject: Lab Report Due Tomorrow\n\n"
        "Please upload your lab report to Canvas before 5 PM tomorrow."
    )
    parsed = parse_raw_email(raw)
    assert parsed.sender == "prof.lee@university.edu"
    assert parsed.subject == "Lab Report Due Tomorrow"
    assert "Canvas" in parsed.body

    analyzer = EmailAnalyzer(model=trained_model)
    results = analyzer.analyze_batch(SAMPLE_EMAILS)
    assert len(results) == len(SAMPLE_EMAILS)
    # Sorted descending by priority_score
    scores = [r.priority_score for r in results]
    assert scores == sorted(scores, reverse=True)
    for res in results:
        assert res.category in CATEGORIES
        assert res.priority in PRIORITY_LEVELS
        assert res.summary


def test_analyze_csv_dataframe(trained_model: EmailClassifierModel) -> None:
    analyzer = EmailAnalyzer(model=trained_model)
    csv_df = pd.read_csv(ROOT_DIR / "sample_emails.csv")
    results = analyzer.analyze_dataframe(csv_df)
    assert len(results) == len(csv_df)
    categories_found = {r.category for r in results}
    assert categories_found == set(CATEGORIES)
