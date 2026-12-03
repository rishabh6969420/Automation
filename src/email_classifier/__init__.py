"""AI-Powered Email Classifier package."""

from .analyzer import EmailAnalysis, EmailAnalyzer
from .data import CATEGORIES, SAMPLE_EMAILS, get_training_dataframe
from .imap_client import (
    IMAPConfig,
    PROVIDER_PRESETS,
    compute_date_bounds,
    fetch_emails_imap,
    fetch_emails_with_total,
    list_imap_folders,
)
from .model import EmailClassifierModel
from .priority import PriorityResult, assign_priority
from .summarizer import summarize_email

__all__ = [
    "CATEGORIES",
    "IMAPConfig",
    "PROVIDER_PRESETS",
    "SAMPLE_EMAILS",
    "EmailAnalysis",
    "EmailAnalyzer",
    "EmailClassifierModel",
    "PriorityResult",
    "assign_priority",
    "compute_date_bounds",
    "fetch_emails_imap",
    "fetch_emails_with_total",
    "get_training_dataframe",
    "list_imap_folders",
    "summarize_email",
]
