"""
Strict Structured Analytics Output Schemas (Day 16 — Track B).

Defines Pydantic v2 contracts (`extra="forbid"`) for reliable LLM/offline
analytical synthesis with strict bounds, DataFrame-leakage prevention,
and cross-format `dataset_version` normalization (`0` <-> `"v0"`).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Union

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.memory.analysis_memory import to_python_native

SourceAgent = Literal["profiler", "eda", "anomaly", "cleaner"]
CoordinationStatus = Literal["complete", "degraded_partial", "conflict_flagged"]
ParseMode = Literal[
    "llm_structured",
    "repaired_json",
    "deterministic_fallback",
    "short_circuit_degraded",
]


def _contains_dataframe_or_series(obj: Any) -> bool:
    """Detect raw pandas DataFrame or Series objects anywhere in a payload."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return True
    if isinstance(obj, dict):
        return any(_contains_dataframe_or_series(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_contains_dataframe_or_series(v) for v in obj)
    return False


def normalize_dataset_version(version: Union[int, str, None]) -> Optional[str]:
    """
    Normalize dataset versions across `int` (`0`, `1`, `2`) and string
    (`"v0"`, `"v1"`, `"0"`, `"1"`) representations into canonical `"vN"` format.
    """
    if version is None or isinstance(version, bool):
        return None
    if isinstance(version, int):
        if version < 0:
            raise ValueError("dataset_version cannot be negative")
        return f"v{version}"
    text = str(version).strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered.startswith("v") and lowered[1:].isdigit():
        return f"v{int(lowered[1:])}"
    if lowered.isdigit():
        return f"v{int(lowered)}"
    return text


def dataset_versions_match(
    expected: Union[int, str, None],
    observed: Union[int, str, None],
) -> bool:
    """Compare expected and observed dataset versions after normalization."""
    exp_norm = normalize_dataset_version(expected)
    obs_norm = normalize_dataset_version(observed)
    if exp_norm is None or obs_norm is None:
        return True
    return exp_norm == obs_norm


class GroundedMetric(BaseModel):
    """Single deterministic metric cited by an analytical synthesis output."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(..., min_length=1)
    value: Union[float, int, str]
    source_agent: SourceAgent
    column: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _reject_pandas_objects(cls, data: Any) -> Any:
        if _contains_dataframe_or_series(data):
            raise ValueError(
                "GroundedMetric must not contain raw pandas DataFrame or Series objects"
            )
        return data

    @field_validator("metric_name", mode="before")
    @classmethod
    def _validate_metric_name(cls, val: Any) -> str:
        if not isinstance(val, str) or not val.strip():
            raise ValueError("metric_name must be a non-empty string")
        return val.strip()

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, val: Any) -> Union[float, int, str]:
        if _contains_dataframe_or_series(val):
            raise ValueError("value must not be a pandas DataFrame or Series")
        native = to_python_native(val)
        if isinstance(native, bool) or not isinstance(native, (int, float, str)):
            raise ValueError("value must be float, int, or str")
        if isinstance(native, float) and (math.isnan(native) or math.isinf(native)):
            raise ValueError("float metric value must be finite")
        return native


class StructuredAnalyticsResponse(BaseModel):
    """
    Strict validated schema for end-of-turn analytical synthesis and reporting.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: Optional[str] = None
    coordination_status: CoordinationStatus
    summary: str = Field(..., min_length=1)
    grounded_metrics: list[GroundedMetric] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    risk_warnings: list[str] = Field(default_factory=list)
    unavailable_analyses: list[str] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    requires_human_approval: bool
    parse_mode: ParseMode
    repair_attempts: int = Field(default=0, ge=0, le=2)

    @model_validator(mode="before")
    @classmethod
    def _reject_dataframe_payload(cls, data: Any) -> Any:
        if _contains_dataframe_or_series(data):
            raise ValueError(
                "StructuredAnalyticsResponse must not contain pandas "
                "DataFrame or Series objects"
            )
        return data

    @field_validator("dataset_id", "summary", mode="before")
    @classmethod
    def _validate_required_text(cls, val: Any) -> str:
        if not isinstance(val, str) or not val.strip():
            raise ValueError("Field must be a non-empty string")
        return val.strip()

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _normalize_version(cls, val: Any) -> Optional[str]:
        if isinstance(val, bool):
            raise ValueError("dataset_version cannot be a boolean")
        if val is not None and not isinstance(val, (int, str)):
            raise ValueError("dataset_version must be str, int, or None")
        return normalize_dataset_version(val)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, val: Any) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("confidence must be a float in [0.0, 1.0]")
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval) or fval < 0.0 or fval > 1.0:
            raise ValueError(f"confidence={val} is outside valid bounds [0.0, 1.0]")
        return round(fval, 4)

    @field_validator("repair_attempts", mode="before")
    @classmethod
    def _validate_repair_attempts(cls, val: Any) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError("repair_attempts must be an integer in [0, 2]")
        if val < 0 or val > 2:
            raise ValueError("repair_attempts must be bounded between 0 and 2")
        return val

    @field_validator("conflicts", mode="before")
    @classmethod
    def _sanitize_conflicts(cls, val: Any) -> list[dict[str, Any]]:
        if val is None:
            return []
        if not isinstance(val, list):
            raise ValueError("conflicts must be a list of dicts")
        if _contains_dataframe_or_series(val):
            raise ValueError("conflicts must not contain DataFrame or Series objects")
        return to_python_native(val)
