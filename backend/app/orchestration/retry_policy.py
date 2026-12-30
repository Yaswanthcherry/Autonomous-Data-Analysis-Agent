"""
Bounded Retry, Per-Worker Timeouts & Structured Error Recovery (Day 13 + Day 25).

Provides deterministic, bounded retry limits, explicit non-retryable exclusions
(preventing `PermissionError` / `FileNotFoundError` from matching `OSError`),
bounded worker timeouts (`WorkerTimeoutError`), and semantic `error_category`
classification without crashing graph state or causing infinite loops.
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Callable, Literal, Optional, TypeVar

from loguru import logger
from pydantic import BaseModel, Field

T = TypeVar("T")

ErrorCategory = Literal[
    "timeout",
    "auth_scope",
    "validation",
    "security_blocked",
    "transient_io",
    "execution_error",
]


class TransientNodeError(RuntimeError):
    """Explicitly retryable transient error inside an orchestration node."""


class NonRetryableNodeError(RuntimeError):
    """Explicitly non-retryable terminal error (validation/auth/policy)."""


class SecurityViolationError(NonRetryableNodeError):
    """Blocked by adversarial / scope / policy guardrails (never retried)."""


class WorkerTimeoutError(TimeoutError):
    """Raised when an execution step exceeds its bounded `timeout_seconds`."""


NON_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    NonRetryableNodeError,
    SecurityViolationError,
    PermissionError,
    ValueError,
    KeyError,
    TypeError,
    FileNotFoundError,
)

DEFAULT_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    TransientNodeError,
    WorkerTimeoutError,
    TimeoutError,
    ConnectionError,
    OSError,
)


def classify_error_category(exc: BaseException) -> ErrorCategory:
    """Map an exception to a semantic reliability error category."""
    if isinstance(exc, SecurityViolationError):
        return "security_blocked"
    if isinstance(exc, PermissionError):
        return "auth_scope"
    if isinstance(exc, (WorkerTimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(
        exc,
        (
            ValueError,
            KeyError,
            TypeError,
            FileNotFoundError,
            NonRetryableNodeError,
        ),
    ):
        return "validation"
    if isinstance(exc, (TransientNodeError, ConnectionError, OSError)):
        return "transient_io"
    return "execution_error"


class RetryConfig(BaseModel):
    """Configuration governing bounded node retries."""

    max_retries: int = Field(default=2, ge=0, le=5)
    base_delay_seconds: float = Field(default=0.01, ge=0.0, le=5.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=5.0)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0, le=600.0)


def _invoke_with_timeout(
    node_name: str,
    fn: Callable[[], T],
    timeout_seconds: Optional[float],
) -> T:
    if timeout_seconds is None or timeout_seconds <= 0:
        return fn()

    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix=f"worker-{node_name}"
    )
    fut = pool.submit(fn)
    try:
        return fut.result(timeout=float(timeout_seconds))
    except concurrent.futures.TimeoutError as exc:
        fut.cancel()
        raise WorkerTimeoutError(
            f"Worker '{node_name}' exceeded timeout of {float(timeout_seconds):.2f}s"
        ) from exc
    finally:
        # Non-blocking shutdown so timed-out threads never stall recovery
        pool.shutdown(wait=False, cancel_futures=True)


def execute_with_bounded_retry(
    node_name: str,
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    base_delay_seconds: float = 0.01,
    backoff_multiplier: float = 2.0,
    timeout_seconds: Optional[float] = None,
    retryable_exceptions: tuple[type[Exception], ...] = DEFAULT_RETRYABLE_EXCEPTIONS,
    non_retryable_exceptions: tuple[type[Exception], ...] = NON_RETRYABLE_EXCEPTIONS,
) -> tuple[Optional[T], list[dict[str, Any]], Optional[dict[str, Any]]]:
    """
    Execute `fn` with per-worker timeout enforcement, explicit non-retryable
    exclusions, and strictly bounded retries (`1 + max_retries` total attempts).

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
            value = _invoke_with_timeout(node_name, fn, timeout_seconds)
            if attempt > 1:
                logger.info(
                    f"[retry:{node_name}] Recovered on attempt {attempt}/{max_attempts}"
                )
            return value, retry_events, None
        except Exception as exc:
            category = classify_error_category(exc)
            # Non-retryable denylist checked FIRST so PermissionError /
            # FileNotFoundError never accidentally retry via OSError inheritance.
            if isinstance(exc, non_retryable_exceptions):
                is_retryable = False
            else:
                is_retryable = isinstance(exc, retryable_exceptions)

            can_retry = is_retryable and (attempt < max_attempts)

            retry_events.append(
                {
                    "node": node_name,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error_type": type(exc).__name__,
                    "error_category": category,
                    "error": str(exc),
                    "retryable": is_retryable,
                    "will_retry": can_retry,
                }
            )

            if can_retry:
                logger.warning(
                    f"[retry:{node_name}] Attempt {attempt}/{max_attempts} failed "
                    f"({type(exc).__name__}/{category}: {exc}); retrying in {delay:.3f}s"
                )
                if delay > 0:
                    time.sleep(delay)
                    delay *= backoff_multiplier
                continue

            logger.error(
                f"[retry:{node_name}] Failed permanently after {attempt}/{max_attempts} "
                f"attempt(s): {type(exc).__name__}/{category}: {exc}"
            )
            error_record = {
                "node": node_name,
                "error_type": type(exc).__name__,
                "error_category": category,
                "message": str(exc),
                "attempts": attempt,
                "recoverable": is_retryable,
            }
            return None, retry_events, error_record

    return (
        None,
        retry_events,
        {
            "node": node_name,
            "error_type": "UnknownError",
            "error_category": "execution_error",
            "message": "Bounded retry loop exited unexpectedly",
            "attempts": max_attempts,
            "recoverable": False,
        },
    )
