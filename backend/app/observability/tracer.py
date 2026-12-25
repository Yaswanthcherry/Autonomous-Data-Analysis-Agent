"""
Structured Analytics Request Tracer (Day 19 — Track B LLMOps).

Emits sanitized JSON-line trace/span events to `backend/logs/analytics_llmops.jsonl`
with optional, non-blocking OpenTelemetry and LangSmith hooks. Enforces strict
DataFrame/Series exclusion and credential redaction.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal, Optional, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.memory.analysis_memory import to_python_native
from app.schemas.analytics_output import normalize_dataset_version

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_LOG_PATH = BACKEND_DIR / "logs" / "analytics_llmops.jsonl"
DEFAULT_PROMPT_VERSION = "day19.v1"

ToolStatus = Literal[
    "ok",
    "partial",
    "failed",
    "pending_approval",
    "rejected",
    "abstained",
    "skipped",
]

# Approximate USD per 1K tokens (input, output) for cost monitoring
_MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "openai/gpt-oss-120b": (0.0005, 0.0015),
    "llama-3.3-70b-versatile": (0.00059, 0.00079),
    "offline_deterministic": (0.0, 0.0),
    "deterministic_tool": (0.0, 0.0),
}

_NON_SECRET_TELEMETRY_KEYS = frozenset(
    {"input_tokens", "output_tokens", "total_tokens", "token_count"}
)
_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|api_key|apikey|authorization|private_key|"
    r"ssh_key|cookie|dsn|connection_string|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\b(sk-[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"\b(gsk_[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"\b(lsv2_[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(postgres(?:ql)?(?:\+\w+)?://[^:\s]+:)[^@\s]+(@)", re.IGNORECASE),
)


def _redact_string(text: str) -> str:
    cleaned = text
    for pat in _SECRET_VALUE_PATTERNS:
        if pat.groups >= 2:
            cleaned = pat.sub(r"\1[REDACTED]\2", cleaned)
        else:
            cleaned = pat.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def sanitize_telemetry_payload(obj: Any, *, key_name: str = "") -> Any:
    """
    Recursively strip raw pandas DataFrame/Series objects and redact credentials
    or secret tokens before emitting telemetry records.
    """
    if (
        key_name
        and key_name.lower() not in _NON_SECRET_TELEMETRY_KEYS
        and _SENSITIVE_KEY_RE.search(key_name)
    ):
        return "[REDACTED]"
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return "[REDACTED_PANDAS_OBJECT]"
    if isinstance(obj, dict):
        return {
            str(k): sanitize_telemetry_payload(v, key_name=str(k))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_telemetry_payload(v) for v in obj]
    native = to_python_native(obj)
    if isinstance(native, str):
        return _redact_string(native)
    return native


def estimate_tokens(text: Any) -> int:
    """Lightweight deterministic token estimator (~4 chars/token) for telemetry."""
    if text is None:
        return 0
    s = str(text)
    if not s.strip():
        return 0
    return max(1, len(s) // 4)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute estimated USD cost for a span given token counts and model."""
    rates = _MODEL_PRICING_PER_1K.get((model or "").strip().lower())
    if rates is None:
        if "deterministic" in (model or "").lower():
            return 0.0
        rates = (0.0005, 0.0015)
    in_rate, out_rate = rates
    cost = (max(0, int(input_tokens)) / 1000.0) * in_rate + (
        max(0, int(output_tokens)) / 1000.0
    ) * out_rate
    return round(cost, 8)


class TraceSpanEvent(BaseModel):
    """Strict Pydantic v2 record written as a single JSON line per span."""

    model_config = ConfigDict(extra="forbid")

    timestamp_ms: float = Field(
        default_factory=lambda: round(time.time() * 1000.0, 3), ge=0.0
    )
    request_id: str = Field(..., min_length=1)
    trace_id: str = Field(..., min_length=1)
    span_id: str = Field(..., min_length=1)
    parent_span_id: Optional[str] = None
    session_id: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_version: Optional[str] = None
    prompt_version: str = DEFAULT_PROMPT_VERSION
    model: str = "deterministic_tool"
    span_name: str = Field(..., min_length=1)
    duration_ms: float = Field(..., ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    tool_status: ToolStatus = "ok"
    parse_mode: Optional[str] = None
    error_type: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _normalize_ver(cls, val: Any) -> Optional[str]:
        return normalize_dataset_version(val)

    @field_validator("metadata", mode="before")
    @classmethod
    def _sanitize_meta(cls, val: Any) -> dict[str, Any]:
        if val is None:
            return {}
        if not isinstance(val, dict):
            return {"value": sanitize_telemetry_payload(val)}
        return sanitize_telemetry_payload(val)

    @field_validator("error_type", mode="before")
    @classmethod
    def _sanitize_err(cls, val: Any) -> Optional[str]:
        if val is None:
            return None
        return _redact_string(str(val))[:200]


@dataclass
class SpanHandle:
    """Mutable handle passed into `with tracer.span(...) as sp:` blocks."""

    request_id: str
    trace_id: str
    span_id: str
    span_name: str
    parent_span_id: Optional[str] = None
    session_id: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_version: Optional[str] = None
    prompt_version: str = DEFAULT_PROMPT_VERSION
    model: str = "deterministic_tool"
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    tool_status: ToolStatus = "ok"
    parse_mode: Optional[str] = None
    error_type: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AnalyticsRequestTracer:
    """
    Thread-safe JSONL tracer for LLMOps span timing, tokens, costs, and status.
    Works 100% locally/offline and triggers optional OpenTelemetry/LangSmith hooks
    only when configured and installed.
    """

    def __init__(
        self,
        log_path: Optional[Union[str, Path]] = None,
        *,
        max_memory_events: int = 2000,
    ) -> None:
        self.log_path = Path(log_path) if log_path else DEFAULT_LOG_PATH
        self._lock = threading.Lock()
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_memory_events)

    def new_trace_context(
        self,
        *,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        root_span_id: Optional[str] = None,
    ) -> dict[str, str]:
        return {
            "request_id": request_id or str(uuid.uuid4()),
            "trace_id": trace_id or uuid.uuid4().hex,
            "root_span_id": root_span_id or uuid.uuid4().hex[:16],
        }

    def emit_span(self, event: Union[TraceSpanEvent, dict[str, Any]]) -> dict[str, Any]:
        """Validate, sanitize, append to JSONL file, and notify optional hooks."""
        if isinstance(event, TraceSpanEvent):
            validated = event
        else:
            sanitized = sanitize_telemetry_payload(event)
            validated = TraceSpanEvent.model_validate(sanitized)

        record = validated.model_dump()
        line = json.dumps(record, ensure_ascii=False)

        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self._buffer.append(record)

        self._export_optional_otel(record)
        return record

    @contextmanager
    def span(
        self,
        span_name: str,
        *,
        request_id: str,
        trace_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        session_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        dataset_version: Union[int, str, None] = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        model: str = "deterministic_tool",
        metadata: Optional[dict[str, Any]] = None,
    ) -> Iterator[SpanHandle]:
        """Measure span execution duration and emit structured JSONL telemetry."""
        handle = SpanHandle(
            request_id=request_id,
            trace_id=trace_id or request_id,
            span_id=uuid.uuid4().hex[:16],
            span_name=span_name,
            parent_span_id=parent_span_id,
            session_id=session_id,
            dataset_id=dataset_id,
            dataset_version=normalize_dataset_version(dataset_version),
            prompt_version=prompt_version,
            model=model,
            metadata=dict(metadata or {}),
        )
        t0 = time.perf_counter()
        try:
            yield handle
        except BaseException as exc:
            if type(exc).__name__ == "GraphInterrupt":
                handle.tool_status = "pending_approval"
                handle.error_type = None
            else:
                handle.tool_status = "failed"
                handle.error_type = type(exc).__name__
            raise
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            cost = (
                handle.estimated_cost_usd
                if handle.estimated_cost_usd is not None
                else estimate_cost_usd(
                    handle.model, handle.input_tokens, handle.output_tokens
                )
            )
            event = TraceSpanEvent(
                request_id=handle.request_id,
                trace_id=handle.trace_id,
                span_id=handle.span_id,
                parent_span_id=handle.parent_span_id,
                session_id=handle.session_id,
                dataset_id=handle.dataset_id,
                dataset_version=handle.dataset_version,
                prompt_version=handle.prompt_version,
                model=handle.model,
                span_name=handle.span_name,
                duration_ms=duration_ms,
                input_tokens=handle.input_tokens,
                output_tokens=handle.output_tokens,
                estimated_cost_usd=cost,
                tool_status=handle.tool_status,
                parse_mode=handle.parse_mode,
                error_type=handle.error_type,
                metadata=handle.metadata,
            )
            self.emit_span(event)

    def read_traces(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read the most recent `limit` trace events from disk (or memory buffer)."""
        capped = max(1, min(int(limit), 5000))
        with self._lock:
            if self.log_path.exists():
                lines = self.log_path.read_text(encoding="utf-8").splitlines()
                events: list[dict[str, Any]] = []
                for line in lines[-capped:]:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, dict):
                            events.append(parsed)
                    except json.JSONDecodeError:
                        continue
                return events
            return list(self._buffer)[-capped:]

    def clear_traces(self) -> None:
        """Reset in-memory buffer and log file (primarily for isolated tests)."""
        with self._lock:
            self._buffer.clear()
            if self.log_path.exists():
                self.log_path.unlink()

    @staticmethod
    def _export_optional_otel(record: dict[str, Any]) -> None:
        """Non-blocking optional OpenTelemetry span hook when SDK is enabled."""
        if os.getenv("ENABLE_OTEL_EXPORT", "").lower() != "true":
            return
        try:
            from opentelemetry import trace  # type: ignore

            tracer = trace.get_tracer("analytics_agent.llmops")
            with tracer.start_as_current_span(record["span_name"]) as otel_span:
                otel_span.set_attribute("request_id", record["request_id"])
                otel_span.set_attribute("tool_status", record["tool_status"])
                otel_span.set_attribute("duration_ms", record["duration_ms"])
        except Exception:
            pass


# Shared singleton tracer for orchestration & API endpoints
analytics_tracer = AnalyticsRequestTracer()
