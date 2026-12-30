"""
Structured Agent Message Contract & Coordination Ledger (Day 14 — Track B).

Defines strict Pydantic v2 `AgentMessageEnvelope` validation (`extra="forbid"`),
DataFrame-leakage prevention, bounded confidence enforcement, and an immutable-style
`CoordinationLedger` that isolates malformed or mismatched envelopes into explicit
`contract_violations` without mutating corrupted state.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.memory.analysis_memory import to_python_native

AgentStatus = Literal["ok", "partial", "failed", "abstained"]

_STATUS_ALIAS_MAP: dict[str, AgentStatus] = {
    "ok": "ok",
    "success": "ok",
    "completed": "ok",
    "partial": "partial",
    "degraded": "partial",
    "failed": "failed",
    "error": "failed",
    "abstained": "abstained",
    "skipped": "abstained",
}


def _contains_dataframe(obj: Any) -> bool:
    """Detect raw pandas DataFrame/Series objects inside envelope payloads."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return True
    if isinstance(obj, dict):
        return any(_contains_dataframe(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_contains_dataframe(v) for v in obj)
    return False


class AgentMessageEnvelope(BaseModel):
    """
    Strict inter-agent communication contract (Pydantic v2, extra="forbid").
    Enforces lightweight evidence references (never raw pandas DataFrames)
    and bounded confidence in [0.0, 1.0].
    """

    model_config = ConfigDict(extra="forbid")

    agent_name: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    status: AgentStatus
    result: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Any] = Field(default_factory=list)
    errors: list[Any] = Field(default_factory=list)
    error_category: Optional[str] = None
    confidence: float
    correlation_id: str = Field(..., min_length=1)
    timestamp_ms: float = Field(
        default_factory=lambda: round(time.time() * 1000.0, 3), ge=0.0
    )

    @field_validator("agent_name", "task_id", "correlation_id", mode="before")
    @classmethod
    def _validate_non_empty_str(cls, val: Any) -> str:
        if not isinstance(val, str) or not val.strip():
            raise ValueError("Must be a non-empty string")
        return val.strip()

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, val: Any) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("confidence must be a numeric float in [0.0, 1.0]")
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval) or fval < 0.0 or fval > 1.0:
            raise ValueError(f"confidence={val} is out of valid bounds [0.0, 1.0]")
        return round(fval, 4)

    @field_validator("result", mode="before")
    @classmethod
    def _validate_result_no_df(cls, val: Any) -> dict[str, Any]:
        if not isinstance(val, dict):
            raise ValueError("result must be a dictionary")
        if _contains_dataframe(val):
            raise ValueError(
                "result must not contain raw pandas DataFrame or Series objects"
            )
        return to_python_native(val)

    @field_validator("evidence", mode="before")
    @classmethod
    def _validate_evidence_no_df(cls, val: Any) -> list[Any]:
        if not isinstance(val, list):
            raise ValueError("evidence must be a list of lightweight references")
        if _contains_dataframe(val):
            raise ValueError(
                "evidence must not contain raw pandas DataFrame or Series objects"
            )
        return to_python_native(val)

    @field_validator("errors", mode="before")
    @classmethod
    def _validate_errors(cls, val: Any) -> list[Any]:
        if not isinstance(val, list):
            raise ValueError("errors must be a list")
        return to_python_native(val)


def normalize_agent_status(raw_status: str) -> AgentStatus:
    """Map common status aliases ('success', 'completed', 'error') into AgentStatus."""
    key = (raw_status or "").strip().lower()
    if key in _STATUS_ALIAS_MAP:
        return _STATUS_ALIAS_MAP[key]
    raise ValueError(f"Unsupported agent status: '{raw_status}'")


def build_agent_envelope(
    *,
    agent_name: str,
    task_id: str,
    status: str,
    result: Optional[dict[str, Any]] = None,
    evidence: Optional[list[Any]] = None,
    errors: Optional[list[Any]] = None,
    error_category: Optional[str] = None,
    confidence: float = 1.0,
    correlation_id: Optional[str] = None,
    timestamp_ms: Optional[float] = None,
) -> AgentMessageEnvelope:
    """Helper to construct a validated `AgentMessageEnvelope` cleanly."""
    normalized_status = normalize_agent_status(status)
    return AgentMessageEnvelope(
        agent_name=agent_name,
        task_id=task_id,
        status=normalized_status,
        result=result if result is not None else {},
        evidence=evidence if evidence is not None else [],
        errors=errors if errors is not None else [],
        error_category=error_category,
        confidence=confidence,
        correlation_id=correlation_id or str(uuid.uuid4()),
        timestamp_ms=(
            timestamp_ms if timestamp_ms is not None else round(time.time() * 1000.0, 3)
        ),
    )


def _extract_evidence_ref(evidence: list[Any], key: str) -> Optional[str]:
    """Find a lightweight reference value (e.g. dataset_id, session_id) in evidence items."""
    for item in evidence:
        if isinstance(item, dict) and item.get(key) is not None:
            return str(item[key])
    return None


def validate_envelope(
    payload: Any,
    *,
    expected_dataset_id: Optional[str] = None,
    expected_session_id: Optional[str] = None,
    expected_correlation_id: Optional[str] = None,
) -> tuple[Optional[AgentMessageEnvelope], Optional[dict[str, Any]]]:
    """
    Validate a raw dict or `AgentMessageEnvelope` against the strict contract
    and optional `dataset_id` / `session_id` / `correlation_id` scoping.

    Returns:
        (validated_envelope, None) on success, or
        (None, contract_violation_dict) on failure without mutating state.
    """
    raw_dict: Optional[dict[str, Any]] = None
    if isinstance(payload, AgentMessageEnvelope):
        raw_dict = payload.model_dump()
    elif isinstance(payload, dict):
        raw_dict = payload
    else:
        return None, {
            "agent_name": "unknown",
            "task_id": "unknown",
            "violation_type": "invalid_payload_type",
            "message": f"Expected dict or AgentMessageEnvelope, got {type(payload).__name__}",
            "raw_keys": [],
        }

    if _contains_dataframe(raw_dict):
        return None, {
            "agent_name": str(raw_dict.get("agent_name", "unknown")),
            "task_id": str(raw_dict.get("task_id", "unknown")),
            "violation_type": "dataframe_in_envelope",
            "message": "Envelope payload contains a raw pandas DataFrame or Series",
            "raw_keys": list(raw_dict.keys()),
        }

    try:
        envelope = AgentMessageEnvelope.model_validate(raw_dict)
    except ValidationError as exc:
        return None, {
            "agent_name": str(raw_dict.get("agent_name", "unknown")),
            "task_id": str(raw_dict.get("task_id", "unknown")),
            "violation_type": "schema_validation_error",
            "message": str(exc),
            "raw_keys": list(raw_dict.keys()),
        }

    if expected_correlation_id and envelope.correlation_id != expected_correlation_id:
        return None, {
            "agent_name": envelope.agent_name,
            "task_id": envelope.task_id,
            "violation_type": "correlation_id_mismatch",
            "message": (
                f"Envelope correlation_id='{envelope.correlation_id}' "
                f"does not match expected '{expected_correlation_id}'"
            ),
            "raw_keys": list(raw_dict.keys()),
        }

    if expected_dataset_id:
        ev_dataset = _extract_evidence_ref(envelope.evidence, "dataset_id")
        if ev_dataset is not None and ev_dataset != expected_dataset_id:
            return None, {
                "agent_name": envelope.agent_name,
                "task_id": envelope.task_id,
                "violation_type": "dataset_id_mismatch",
                "message": (
                    f"Envelope evidence dataset_id='{ev_dataset}' "
                    f"does not match active dataset_id='{expected_dataset_id}'"
                ),
                "raw_keys": list(raw_dict.keys()),
            }

    if expected_session_id:
        ev_session = _extract_evidence_ref(envelope.evidence, "session_id")
        if ev_session is not None and ev_session != expected_session_id:
            return None, {
                "agent_name": envelope.agent_name,
                "task_id": envelope.task_id,
                "violation_type": "session_id_mismatch",
                "message": (
                    f"Envelope evidence session_id='{ev_session}' "
                    f"does not match active session_id='{expected_session_id}'"
                ),
                "raw_keys": list(raw_dict.keys()),
            }

    return envelope, None


class CoordinationLedger:
    """
    Append-only per-turn coordinator ledger that separates valid envelopes from
    `contract_violations` without corrupting shared orchestration state.
    """

    def __init__(
        self,
        *,
        expected_dataset_id: Optional[str] = None,
        expected_session_id: Optional[str] = None,
        expected_correlation_id: Optional[str] = None,
    ) -> None:
        self.expected_dataset_id = expected_dataset_id
        self.expected_session_id = expected_session_id
        self.expected_correlation_id = expected_correlation_id
        self.messages: list[AgentMessageEnvelope] = []
        self.contract_violations: list[dict[str, Any]] = []

    def record(self, payload: Any) -> tuple[bool, Optional[dict[str, Any]]]:
        """Validate and record a message envelope or quarantine it into `contract_violations`."""
        envelope, violation = validate_envelope(
            payload,
            expected_dataset_id=self.expected_dataset_id,
            expected_session_id=self.expected_session_id,
            expected_correlation_id=self.expected_correlation_id,
        )
        if violation is not None or envelope is None:
            self.contract_violations.append(to_python_native(violation))
            return False, violation
        self.messages.append(envelope)
        return True, None

    def record_many(self, payloads: list[Any]) -> None:
        for item in payloads:
            self.record(item)

    def serialized_messages(self) -> list[dict[str, Any]]:
        return [to_python_native(m.model_dump()) for m in self.messages]

    def summary(self) -> dict[str, Any]:
        return to_python_native(
            {
                "valid_count": len(self.messages),
                "violation_count": len(self.contract_violations),
                "agents_reported": [m.agent_name for m in self.messages],
                "statuses": {m.agent_name: m.status for m in self.messages},
            }
        )
