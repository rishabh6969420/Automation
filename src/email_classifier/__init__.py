"""AI-Powered Email Classifier package."""

from .analyzer import EmailAnalysis, EmailAnalyzer
from .data import CATEGORIES, SAMPLE_EMAILS, get_training_dataframe
from .imap_client import (
    IMAPConfig,
    PROVIDER_PRESETS,
    compute_date_bounds,
    fetch_emails_imap,
    fetch_emails_with_total,
    fetch_sender_emails_imap,
    list_imap_folders,
    move_uids_to_trash,
)
from .model import EmailClassifierModel
from .priority import PriorityResult, assign_priority
from .subscriptions import (
    AutoTrashRule,
    AutoTrashRuleStore,
    SubscriptionGroup,
    attempt_one_click_unsubscribe,
    group_emails_by_sender,
    is_otp_or_code_email,
    partition_emails_for_auto_trash,
)
from .summarizer import summarize_email

__all__ = [
    "CATEGORIES",
    "IMAPConfig",
    "PROVIDER_PRESETS",
    "SAMPLE_EMAILS",
    "AutoTrashRule",
    "AutoTrashRuleStore",
    "EmailAnalysis",
    "EmailAnalyzer",
    "EmailClassifierModel",
    "PriorityResult",
    "SubscriptionGroup",
    "assign_priority",
    "attempt_one_click_unsubscribe",
    "compute_date_bounds",
    "fetch_emails_imap",
    "fetch_emails_with_total",
    "fetch_sender_emails_imap",
    "get_training_dataframe",
    "group_emails_by_sender",
    "is_otp_or_code_email",
    "list_imap_folders",
    "move_uids_to_trash",
    "partition_emails_for_auto_trash",
    "summarize_email",
]
