"""AI-Powered Email Classifier package."""

from .analyzer import EmailAnalysis, EmailAnalyzer
from .data import CATEGORIES, SAMPLE_EMAILS, get_training_dataframe
from .model import EmailClassifierModel
from .priority import PriorityResult, assign_priority
from .summarizer import summarize_email

__all__ = [
    "CATEGORIES",
    "SAMPLE_EMAILS",
    "EmailAnalysis",
    "EmailAnalyzer",
    "EmailClassifierModel",
    "PriorityResult",
    "assign_priority",
    "get_training_dataframe",
    "summarize_email",
]
