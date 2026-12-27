"""Adversarial security guardrails and red-team sanitization utilities (Day 21)."""

from app.security.adversarial_guard import (
    DATASET_ID_PATTERN,
    SecurityGuardResult,
    contains_indirect_injection_patterns,
    evaluate_user_prompt,
    isolate_untrusted_dataset_text,
    sanitize_error_message,
    sanitize_secret_and_frame_output,
    validate_dataset_scope,
    wrap_untrusted_data_context,
)

__all__ = [
    "DATASET_ID_PATTERN",
    "SecurityGuardResult",
    "contains_indirect_injection_patterns",
    "evaluate_user_prompt",
    "isolate_untrusted_dataset_text",
    "sanitize_error_message",
    "sanitize_secret_and_frame_output",
    "validate_dataset_scope",
    "wrap_untrusted_data_context",
]
