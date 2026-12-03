"""AI-Powered Email Classifier package."""

from .analyzer import EmailAnalysis, EmailAnalyzer
from .data import CATEGORIES, SAMPLE_EMAILS, get_training_dataframe
from .imap_client import IMAPConfig, PROVIDER_PRESETS, fetch_emails_imap, list_imap_folders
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
    "fetch_emails_imap",
    "get_training_dataframe",
    "list_imap_folders",
    "summarize_email",
]
