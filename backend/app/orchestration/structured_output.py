"""
Reliable Structured Output Parser, Bounded Repair Retries & Grounded Fallback (Day 16).

Safely parses raw LLM responses (clean JSON, Markdown code fences, or mixed prose)
into strict `StructuredAnalyticsResponse` objects, enforces active-turn
`dataset_id` / `dataset_version` scoping, executes up to `max_retries=2` targeted
repair prompts with exact Pydantic validation errors, and falls back deterministically
to verified `profile_result`, `eda_result`, `anomaly_result`, and `conflicts`.
"""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, Optional, Union

from pydantic import ValidationError

from app.memory.analysis_memory import to_python_native
from app.schemas.analytics_output import (
    GroundedMetric,
    ParseMode,
    StructuredAnalyticsResponse,
    _contains_dataframe_or_series,
    dataset_versions_match,
    normalize_dataset_version,
)
from app.security.adversarial_guard import (
    sanitize_error_message,
    sanitize_secret_and_frame_output,
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_json_dict(raw_text: Any) -> dict[str, Any]:
    """
    Extract a JSON object (`dict`) from a dict, raw JSON string,
    Markdown code fence, or mixed prose containing balanced JSON braces.
    """
    if _contains_dataframe_or_series(raw_text):
        raise ValueError(
            "Raw pandas DataFrame or Series objects cannot be parsed into analytics JSON"
        )

    if isinstance(raw_text, dict):
        return dict(raw_text)

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty or non-string LLM output; expected JSON object")

    text = raw_text.strip()

    # 1. Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fences (```json ... ``` or ``` ... ```)
    for match in _CODE_FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Balanced JSON object embedded in mixed prose
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            parsed, _end = decoder.raw_decode(text, brace_pos)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    raise ValueError("Could not extract a valid JSON object from LLM output")


def extract_grounded_metrics(
    *,
    profile_result: Optional[dict[str, Any]] = None,
    eda_result: Optional[dict[str, Any]] = None,
    anomaly_result: Optional[dict[str, Any]] = None,
) -> list[GroundedMetric]:
    """Build strictly grounded metrics directly from deterministic tool outputs."""
    metrics: list[GroundedMetric] = []

    if isinstance(profile_result, dict):
        shape = profile_result.get("shape") or {}
        rows = (
            profile_result.get("rows")
            if profile_result.get("rows") is not None
            else shape.get("rows")
        )
        cols = (
            profile_result.get("cols")
            if profile_result.get("cols") is not None
            else shape.get("cols")
        )
        if rows is not None and not isinstance(rows, bool):
            metrics.append(
                GroundedMetric(
                    metric_name="row_count",
                    value=int(rows),
                    source_agent="profiler",
                )
            )
        if cols is not None and not isinstance(cols, bool):
            metrics.append(
                GroundedMetric(
                    metric_name="column_count",
                    value=int(cols),
                    source_agent="profiler",
                )
            )
        dups = profile_result.get("duplicate_rows")
        if dups is not None and not isinstance(dups, bool):
            metrics.append(
                GroundedMetric(
                    metric_name="duplicate_rows",
                    value=int(dups),
                    source_agent="profiler",
                )
            )
        mem_mb = profile_result.get("memory_mb")
        if mem_mb is not None and not isinstance(mem_mb, bool):
            metrics.append(
                GroundedMetric(
                    metric_name="memory_mb",
                    value=round(float(mem_mb), 4),
                    source_agent="profiler",
                )
            )

    if isinstance(eda_result, dict):
        task_type = eda_result.get("task_type")
        if task_type:
            metrics.append(
                GroundedMetric(
                    metric_name="task_type",
                    value=str(task_type),
                    source_agent="eda",
                )
            )
        target = eda_result.get("target_candidate")
        if target:
            metrics.append(
                GroundedMetric(
                    metric_name="target_candidate",
                    value=str(target),
                    source_agent="eda",
                    column=str(target),
                )
            )
        skewed = eda_result.get("skewed_columns")
        if isinstance(skewed, list):
            metrics.append(
                GroundedMetric(
                    metric_name="skewed_columns_count",
                    value=len(skewed),
                    source_agent="eda",
                )
            )

    if isinstance(anomaly_result, dict):
        iso = anomaly_result.get("isolation_forest")
        if isinstance(iso, dict) and iso.get("count") is not None:
            metrics.append(
                GroundedMetric(
                    metric_name="isolation_forest_anomalies",
                    value=int(iso["count"]),
                    source_agent="anomaly",
                )
            )
        iqr = anomaly_result.get("iqr")
        if isinstance(iqr, dict):
            total_iqr = sum(
                int(v.get("count", 0)) for v in iqr.values() if isinstance(v, dict)
            )
            metrics.append(
                GroundedMetric(
                    metric_name="iqr_outlier_cells",
                    value=total_iqr,
                    source_agent="anomaly",
                )
            )

    return metrics


def build_deterministic_analytics_fallback(
    *,
    dataset_id: str,
    dataset_version: Union[int, str, None] = None,
    profile_result: Optional[dict[str, Any]] = None,
    eda_result: Optional[dict[str, Any]] = None,
    anomaly_result: Optional[dict[str, Any]] = None,
    conflicts: Optional[list[dict[str, Any]]] = None,
    coordination_status: str = "complete",
    unavailable_analyses: Optional[list[str]] = None,
    requires_human_approval: bool = False,
    repair_attempts: int = 0,
    parse_mode: ParseMode = "deterministic_fallback",
) -> StructuredAnalyticsResponse:
    """
    Construct a 100% deterministic, grounded `StructuredAnalyticsResponse`
    directly from verified tool results without inventing unverified claims.
    """
    clean_conflicts = to_python_native(conflicts or [])
    clean_unavailable = list(unavailable_analyses or [])
    metrics = extract_grounded_metrics(
        profile_result=profile_result,
        eda_result=eda_result,
        anomaly_result=anomaly_result,
    )

    findings: list[str] = []
    risk_warnings: list[str] = []

    if isinstance(profile_result, dict):
        shape = profile_result.get("shape") or {}
        rows = (
            profile_result.get("rows")
            if profile_result.get("rows") is not None
            else shape.get("rows")
        )
        cols = (
            profile_result.get("cols")
            if profile_result.get("cols") is not None
            else shape.get("cols")
        )
        dups = profile_result.get("duplicate_rows", 0)
        findings.append(
            f"Profiled dataset `{dataset_id}`: {rows} rows × {cols} columns, "
            f"{dups} duplicate rows."
        )

    if isinstance(eda_result, dict):
        task_type = eda_result.get("task_type") or "unknown"
        target = eda_result.get("target_candidate") or "N/A"
        findings.append(f"EDA detected `{task_type}` structure with target `{target}`.")

    if isinstance(anomaly_result, dict):
        iso_count = (anomaly_result.get("isolation_forest") or {}).get("count", 0)
        iqr_cells = sum(
            int(v.get("count", 0))
            for v in (anomaly_result.get("iqr") or {}).values()
            if isinstance(v, dict)
        )
        findings.append(
            f"Anomaly checks flagged {iqr_cells} IQR outlier cells and "
            f"{iso_count} Isolation Forest rows."
        )

    if clean_unavailable:
        risk_warnings.append(
            "Partial execution — unavailable analyses: " + ", ".join(clean_unavailable)
        )
    if clean_conflicts:
        risk_warnings.append(
            f"Detected {len(clean_conflicts)} cross-agent conflict(s); "
            "deterministic metrics take precedence."
        )
    if not findings:
        findings.append(
            f"No deterministic analytical branches completed for `{dataset_id}`."
        )

    # Bounded confidence reflects branch completeness and conflict penalties
    core_ok = sum(
        1 for branch in (profile_result, eda_result, anomaly_result) if branch
    )
    confidence_by_branches = {3: 0.85, 2: 0.65, 1: 0.45, 0: 0.25}
    confidence = confidence_by_branches[core_ok]
    if clean_conflicts:
        confidence = max(0.1, round(confidence - 0.2, 4))

    effective_status = coordination_status
    if clean_conflicts and effective_status == "complete":
        effective_status = "conflict_flagged"
    elif clean_unavailable and effective_status == "complete":
        effective_status = "degraded_partial"

    norm_status = (
        effective_status
        if effective_status in ("complete", "degraded_partial", "conflict_flagged")
        else "degraded_partial"
    )
    bounded_repairs = min(max(int(repair_attempts), 0), 2)
    summary = " ".join(findings)

    return StructuredAnalyticsResponse(
        dataset_id=dataset_id,
        dataset_version=normalize_dataset_version(dataset_version),
        coordination_status=norm_status,  # type: ignore[arg-type]
        summary=summary,
        grounded_metrics=metrics,
        key_findings=findings,
        risk_warnings=risk_warnings,
        unavailable_analyses=clean_unavailable,
        conflicts=clean_conflicts,
        confidence=confidence,
        requires_human_approval=bool(requires_human_approval),
        parse_mode=parse_mode,
        repair_attempts=bounded_repairs,
    )


def _format_repair_prompt(
    *,
    broken_output: Any,
    errors: list[dict[str, Any]],
    dataset_id: str,
    dataset_version: Optional[str],
    coordination_status: str,
) -> str:
    schema_json = json.dumps(StructuredAnalyticsResponse.model_json_schema(), indent=2)
    err_json = json.dumps(to_python_native(errors), indent=2)
    return (
        "Your previous analytics response failed strict Pydantic validation.\n"
        f"Active dataset_id='{dataset_id}', "
        f"dataset_version={json.dumps(dataset_version)}, "
        f"coordination_status='{coordination_status}'.\n\n"
        f"Validation errors:\n{err_json}\n\n"
        "Return ONLY a single valid JSON object matching this schema "
        "(no extra keys, no markdown prose):\n"
        f"{schema_json}\n\n"
        f"Previous invalid output:\n{str(broken_output)[:2000]}"
    )


def _invoke_repair_fn(
    llm_repair_fn: Callable[..., Any],
    *,
    broken_output: Any,
    errors: list[dict[str, Any]],
    attempt: int,
    dataset_id: str,
    dataset_version: Optional[str],
    coordination_status: str,
) -> Any:
    sig = inspect.signature(llm_repair_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if len(params) == 1 and not has_varargs:
        prompt = _format_repair_prompt(
            broken_output=broken_output,
            errors=errors,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            coordination_status=coordination_status,
        )
        return llm_repair_fn(prompt)
    if len(params) == 2 and not has_varargs:
        return llm_repair_fn(broken_output, errors)
    return llm_repair_fn(broken_output, errors, attempt)


def parse_and_validate_analytics_output(
    raw_text: Any,
    *,
    dataset_id: str,
    dataset_version: Union[int, str, None] = None,
    profile_result: Optional[dict[str, Any]] = None,
    eda_result: Optional[dict[str, Any]] = None,
    anomaly_result: Optional[dict[str, Any]] = None,
    conflicts: Optional[list[dict[str, Any]]] = None,
    coordination_status: str = "complete",
    unavailable_analyses: Optional[list[str]] = None,
    requires_human_approval: bool = False,
    llm_repair_fn: Optional[Callable[..., Any]] = None,
    max_retries: int = 2,
) -> tuple[StructuredAnalyticsResponse, list[dict[str, Any]]]:
    """
    Parse and strictly validate LLM analytics output into `StructuredAnalyticsResponse`.

    Runs up to `max_retries` (capped at 2) repair calls passing exact validation
    errors back to `llm_repair_fn`, and falls back deterministically when offline
    or retries are exhausted.
    """
    bounded_max = min(max(int(max_retries), 0), 2)
    norm_expected_version = normalize_dataset_version(dataset_version)
    validation_errors: list[dict[str, Any]] = []

    current_raw = raw_text
    for attempt in range(bounded_max + 1):
        # Empty/None initial output with no repair function short-circuits directly
        if current_raw is None or (
            isinstance(current_raw, str) and not current_raw.strip()
        ):
            validation_errors.append(
                {
                    "attempt": attempt,
                    "error_type": "empty_output",
                    "message": "No LLM output available for structured parsing.",
                }
            )
            if attempt >= bounded_max or llm_repair_fn is None:
                break
            try:
                current_raw = _invoke_repair_fn(
                    llm_repair_fn,
                    broken_output=current_raw,
                    errors=validation_errors[-1:],
                    attempt=attempt + 1,
                    dataset_id=dataset_id,
                    dataset_version=norm_expected_version,
                    coordination_status=coordination_status,
                )
            except Exception as repair_exc:
                validation_errors.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": f"repair_call_failed:{type(repair_exc).__name__}",
                        "message": sanitize_error_message(repair_exc),
                    }
                )
                break
            continue

        try:
            candidate = _extract_json_dict(current_raw)
        except ValueError as json_exc:
            err_entry = {
                "attempt": attempt,
                "error_type": "json_parse_error",
                "message": str(json_exc),
            }
            validation_errors.append(err_entry)
            if attempt >= bounded_max or llm_repair_fn is None:
                break
            try:
                current_raw = _invoke_repair_fn(
                    llm_repair_fn,
                    broken_output=current_raw,
                    errors=[err_entry],
                    attempt=attempt + 1,
                    dataset_id=dataset_id,
                    dataset_version=norm_expected_version,
                    coordination_status=coordination_status,
                )
            except Exception as repair_exc:
                validation_errors.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": f"repair_call_failed:{type(repair_exc).__name__}",
                        "message": sanitize_error_message(repair_exc),
                    }
                )
                break
            continue

        # Cross-dataset / stale version leakage guard BEFORE accepting candidate
        observed_ds = candidate.get("dataset_id")
        if observed_ds is not None and str(observed_ds).strip() != dataset_id:
            err_entry = {
                "attempt": attempt,
                "error_type": "dataset_id_mismatch",
                "message": (
                    f"Cross-dataset leakage rejected: expected dataset_id='{dataset_id}', "
                    f"got '{observed_ds}'."
                ),
            }
            validation_errors.append(err_entry)
            if attempt >= bounded_max or llm_repair_fn is None:
                break
            try:
                current_raw = _invoke_repair_fn(
                    llm_repair_fn,
                    broken_output=current_raw,
                    errors=[err_entry],
                    attempt=attempt + 1,
                    dataset_id=dataset_id,
                    dataset_version=norm_expected_version,
                    coordination_status=coordination_status,
                )
            except Exception as repair_exc:
                validation_errors.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": f"repair_call_failed:{type(repair_exc).__name__}",
                        "message": sanitize_error_message(repair_exc),
                    }
                )
                break
            continue

        observed_ver = candidate.get("dataset_version")
        if (
            norm_expected_version is not None
            and observed_ver is not None
            and not dataset_versions_match(norm_expected_version, observed_ver)
        ):
            err_entry = {
                "attempt": attempt,
                "error_type": "dataset_version_mismatch",
                "message": (
                    f"Version mismatch rejected: expected '{norm_expected_version}', "
                    f"got '{observed_ver}'."
                ),
            }
            validation_errors.append(err_entry)
            if attempt >= bounded_max or llm_repair_fn is None:
                break
            try:
                current_raw = _invoke_repair_fn(
                    llm_repair_fn,
                    broken_output=current_raw,
                    errors=[err_entry],
                    attempt=attempt + 1,
                    dataset_id=dataset_id,
                    dataset_version=norm_expected_version,
                    coordination_status=coordination_status,
                )
            except Exception as repair_exc:
                validation_errors.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": f"repair_call_failed:{type(repair_exc).__name__}",
                        "message": sanitize_error_message(repair_exc),
                    }
                )
                break
            continue

        # Inject server-derived metadata only if omitted cleanly
        payload = dict(candidate)
        payload.setdefault(
            "parse_mode",
            "repaired_json" if attempt >= 1 else "llm_structured",
        )
        payload.setdefault("repair_attempts", attempt)

        try:
            validated = StructuredAnalyticsResponse.model_validate(payload)
        except ValidationError as val_exc:
            err_details = [
                {
                    "attempt": attempt,
                    "error_type": "pydantic_validation_error",
                    "loc": [str(part) for part in err.get("loc", ())],
                    "message": err.get("msg", str(val_exc)),
                    "type": err.get("type", "value_error"),
                }
                for err in val_exc.errors()
            ]
            validation_errors.extend(err_details)
            if attempt >= bounded_max or llm_repair_fn is None:
                break
            try:
                current_raw = _invoke_repair_fn(
                    llm_repair_fn,
                    broken_output=current_raw,
                    errors=err_details,
                    attempt=attempt + 1,
                    dataset_id=dataset_id,
                    dataset_version=norm_expected_version,
                    coordination_status=coordination_status,
                )
            except Exception as repair_exc:
                validation_errors.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": f"repair_call_failed:{type(repair_exc).__name__}",
                        "message": sanitize_error_message(repair_exc),
                    }
                )
                break
            continue

        # Enforce truthful parse_mode, repair_attempts, dataset_version, conflicts,
        # unavailable_analyses, and HITL approval flags without losing upstream facts
        merged_conflicts = validated.conflicts or to_python_native(conflicts or [])
        merged_unavailable = sorted(
            set(validated.unavailable_analyses) | set(unavailable_analyses or [])
        )
        effective_status = coordination_status
        if merged_conflicts:
            effective_status = "conflict_flagged"
        elif merged_unavailable and effective_status == "complete":
            effective_status = "degraded_partial"
        elif validated.coordination_status != "complete":
            effective_status = validated.coordination_status

        adjusted_confidence = validated.confidence
        if merged_conflicts:
            adjusted_confidence = min(adjusted_confidence, 0.75)

        final_mode: ParseMode = "repaired_json" if attempt >= 1 else "llm_structured"
        final_version = validated.dataset_version or norm_expected_version
        sanitized_summary = str(sanitize_secret_and_frame_output(validated.summary))
        sanitized_findings = [
            str(sanitize_secret_and_frame_output(item))
            for item in validated.key_findings
        ]
        sanitized_warnings = [
            str(sanitize_secret_and_frame_output(item))
            for item in validated.risk_warnings
        ]
        sanitized_metrics = [
            m.model_copy(
                update={
                    "value": (
                        sanitize_secret_and_frame_output(m.value)
                        if isinstance(m.value, str)
                        else m.value
                    )
                }
            )
            for m in validated.grounded_metrics
        ]
        final_resp = validated.model_copy(
            update={
                "dataset_version": final_version,
                "coordination_status": effective_status,
                "summary": sanitized_summary,
                "grounded_metrics": sanitized_metrics,
                "key_findings": sanitized_findings,
                "risk_warnings": sanitized_warnings,
                "conflicts": merged_conflicts,
                "unavailable_analyses": merged_unavailable,
                "confidence": round(adjusted_confidence, 4),
                "requires_human_approval": bool(
                    requires_human_approval or validated.requires_human_approval
                ),
                "parse_mode": final_mode,
                "repair_attempts": attempt,
            }
        )
        return final_resp, sanitize_secret_and_frame_output(validation_errors)

    # Exhausted retries or offline LLM -> deterministic grounded fallback
    has_any_core = any(
        branch is not None for branch in (profile_result, eda_result, anomaly_result)
    )
    fallback_mode: ParseMode = (
        "short_circuit_degraded"
        if (coordination_status == "degraded_partial" and not has_any_core)
        else "deterministic_fallback"
    )
    attempts_used = min(
        bounded_max,
        len(
            {e.get("attempt", 0) for e in validation_errors if e.get("attempt", 0) > 0}
        ),
    )
    fallback = build_deterministic_analytics_fallback(
        dataset_id=dataset_id,
        dataset_version=norm_expected_version,
        profile_result=profile_result,
        eda_result=eda_result,
        anomaly_result=anomaly_result,
        conflicts=conflicts,
        coordination_status=coordination_status,
        unavailable_analyses=unavailable_analyses,
        requires_human_approval=requires_human_approval,
        repair_attempts=attempts_used,
        parse_mode=fallback_mode,
    )
    return fallback, sanitize_secret_and_frame_output(validation_errors)
