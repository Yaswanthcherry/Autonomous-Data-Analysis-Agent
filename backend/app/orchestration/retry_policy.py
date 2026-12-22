"""
Bounded Retry & Structured Error Recovery Utilities for LangGraph Nodes.

Provides deterministic, bounded retry limits and structured diagnostic error
records so transient tool/node failures recover cleanly or degrade gracefully
without crashing the graph state or causing infinite loops.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, TypeVar

from loguru import logger
from pydantic import BaseModel, Field

T = TypeVar("T")


class TransientNodeError(RuntimeError):
    """Explicitly retryable transient error inside an orchestration node."""


DEFAULT_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    TransientNodeError,
    TimeoutError,
    ConnectionError,
    OSError,
)


class RetryConfig(BaseModel):
    """Configuration governing bounded node retries."""

    max_retries: int = Field(default=2, ge=0, le=5)
    base_delay_seconds: float = Field(default=0.01, ge=0.0, le=5.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=5.0)


def execute_with_bounded_retry(
    node_name: str,
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    base_delay_seconds: float = 0.01,
    backoff_multiplier: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] = DEFAULT_RETRYABLE_EXCEPTIONS,
) -> tuple[Optional[T], list[dict[str, Any]], Optional[dict[str, Any]]]:
    """
    Execute `fn` with strictly bounded retries (`1 + max_retries` total attempts).

    Returns:
        (result, retry_events, error_record)
        - On success (including after transient retries): `(value, retry_events, None)`
        - On exhaustion or non-retryable error: `(None, retry_events, error_dict)`
    """
    bounded_retries = max(0, min(int(max_retries), 5))
    max_attempts = 1 + bounded_retries
    delay = max(0.0, float(base_delay_seconds))
    retry_events: list[dict[str, Any]] = []

    for attempt in range(1, max_attempts + 1):
        try:
            value = fn()
            if attempt > 1:
                logger.info(
                    f"[retry:{node_name}] Recovered on attempt {attempt}/{max_attempts}"
                )
            return value, retry_events, None
        except Exception as exc:
            is_retryable = isinstance(exc, retryable_exceptions)
            can_retry = is_retryable and (attempt < max_attempts)

            retry_events.append(
                {
                    "node": node_name,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "retryable": is_retryable,
                    "will_retry": can_retry,
                }
            )

            if can_retry:
                logger.warning(
                    f"[retry:{node_name}] Attempt {attempt}/{max_attempts} failed "
                    f"({type(exc).__name__}: {exc}); retrying in {delay:.3f}s"
                )
                if delay > 0:
                    time.sleep(delay)
                    delay *= backoff_multiplier
                continue

            logger.error(
                f"[retry:{node_name}] Failed permanently after {attempt}/{max_attempts} "
                f"attempt(s): {type(exc).__name__}: {exc}"
            )
            error_record = {
                "node": node_name,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "attempts": attempt,
                "recoverable": is_retryable,
            }
            return None, retry_events, error_record

    # Unreachable defensively
    return (
        None,
        retry_events,
        {
            "node": node_name,
            "error_type": "UnknownError",
            "message": "Bounded retry loop exited unexpectedly",
            "attempts": max_attempts,
            "recoverable": False,
        },
    )
