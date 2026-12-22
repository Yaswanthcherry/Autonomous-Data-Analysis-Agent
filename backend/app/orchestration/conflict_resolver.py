"""
Cross-Agent Conflict Detection & Resolution (Day 14 — Track B).

Cross-checks validated `AgentMessageEnvelope` outputs from:
  - ProfilerAgent (`profiling` / `DataProfiler`)
  - AnomalyDetector / CleanerAgent (`quality` / `anomaly_detection`)
  - EDAAgent (`eda` / `EDAService`)
  - InsightAgent (`insights` / LLM narrative)
  - Stale vs. updated `dataset_id` / `dataset_version` references

Deterministic rules:
  1. Prefer deterministic profiling, quality, and EDA metrics over ungrounded LLM text.
  2. Flag dataset_id / dataset_version drift across envelopes.
  3. Record every contradiction in `conflicts_detected`, downgrade confidence, and
     surface an analytical review warning rather than fabricating consensus.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.memory.analysis_memory import to_python_native
from app.orchestration.contracts import AgentMessageEnvelope

CoordinationStatus = Literal["complete", "degraded_partial", "conflict_flagged"]


class ConflictResolutionReport(BaseModel):
    """Structured output of cross-agent consistency checks."""

    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    adjusted_confidences: dict[str, float] = Field(default_factory=dict)
    coordination_status: CoordinationStatus = "complete"
    review_warnings: list[str] = Field(default_factory=list)
    canonical_facts: dict[str, Any] = Field(default_factory=dict)


def _extract_evidence_dict(envelope: AgentMessageEnvelope) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for item in envelope.evidence:
        if isinstance(item, dict):
            merged.update(item)
    return merged


def _find_envelope(
    envelopes: list[AgentMessageEnvelope],
    *agent_names: str,
) -> Optional[AgentMessageEnvelope]:
    targets = {n.lower() for n in agent_names}
    for env in envelopes:
        if env.agent_name.lower() in targets:
            return env
    return None


def _downgrade_confidence(
    current: float, penalty: float = 0.35, floor: float = 0.1
) -> float:
    return round(max(floor, min(1.0, float(current) - penalty)), 4)


def resolve_conflicts(
    envelopes: list[AgentMessageEnvelope],
    *,
    active_dataset_id: Optional[str] = None,
    active_dataset_version: Optional[int] = None,
    contract_violations: Optional[list[dict[str, Any]]] = None,
) -> ConflictResolutionReport:
    """
    Detect contradictions across parallel agent envelopes and deterministically
    resolve ground-truth facts while downgrading conflicting confidence scores.
    """
    conflicts: list[dict[str, Any]] = []
    review_warnings: list[str] = []
    adjusted: dict[str, float] = {env.agent_name: env.confidence for env in envelopes}

    profiling_env = _find_envelope(envelopes, "ProfilerAgent", "profiling", "profiler")
    quality_env = _find_envelope(
        envelopes, "AnomalyDetector", "CleanerAgent", "quality", "anomaly_detection"
    )
    eda_env = _find_envelope(
        envelopes, "EDAAgent", "eda", "statistics", "statistics_agent"
    )
    insights_env = _find_envelope(
        envelopes, "InsightAgent", "insights", "insights_agent"
    )

    # ── 1. Stale vs. updated dataset_id / dataset_version checks ──────────────
    seen_datasets: dict[str, str] = {}
    seen_versions: dict[str, int] = {}
    for env in envelopes:
        ev = _extract_evidence_dict(env)
        if ev.get("dataset_id") is not None:
            ds_id = str(ev["dataset_id"])
            seen_datasets[env.agent_name] = ds_id
            if active_dataset_id and ds_id != active_dataset_id:
                conflicts.append(
                    {
                        "conflict_type": "dataset_id_mismatch",
                        "agents": [env.agent_name],
                        "expected": active_dataset_id,
                        "observed": ds_id,
                        "resolution": (
                            f"Prefer active dataset_id='{active_dataset_id}'; "
                            f"mark '{env.agent_name}' stale."
                        ),
                        "severity": "high",
                    }
                )
                adjusted[env.agent_name] = _downgrade_confidence(
                    adjusted[env.agent_name], penalty=0.45
                )

        if ev.get("dataset_version") is not None:
            try:
                ver = int(ev["dataset_version"])
                seen_versions[env.agent_name] = ver
                if active_dataset_version is not None and ver != int(
                    active_dataset_version
                ):
                    conflicts.append(
                        {
                            "conflict_type": "dataset_version_drift",
                            "agents": [env.agent_name],
                            "expected": int(active_dataset_version),
                            "observed": ver,
                            "resolution": (
                                f"Prefer active dataset_version=v{active_dataset_version}; "
                                f"downgrade stale v{ver} output from '{env.agent_name}'."
                            ),
                            "severity": "high",
                        }
                    )
                    adjusted[env.agent_name] = _downgrade_confidence(
                        adjusted[env.agent_name], penalty=0.4
                    )
            except (TypeError, ValueError):
                pass

    if len(set(seen_datasets.values())) > 1:
        conflicts.append(
            {
                "conflict_type": "cross_agent_dataset_id_disagreement",
                "agents": list(seen_datasets.keys()),
                "values": seen_datasets,
                "resolution": (
                    "Cross-agent outputs span different dataset_ids; "
                    "manual review required."
                ),
                "severity": "high",
            }
        )
    if len(set(seen_versions.values())) > 1:
        max_ver = max(seen_versions.values())
        conflicts.append(
            {
                "conflict_type": "cross_agent_dataset_version_disagreement",
                "agents": list(seen_versions.keys()),
                "values": seen_versions,
                "resolution": f"Prefer latest version v{max_ver} outputs over stale versions.",
                "severity": "high",
            }
        )

    # ── 2. Canonical deterministic facts (Profiling + Quality + EDA) ──────────
    canonical_facts: dict[str, Any] = {}
    if profiling_env and profiling_env.status in ("ok", "partial"):
        prof = profiling_env.result
        shape = prof.get("shape") or {}
        prof_rows = (
            prof.get("rows") if prof.get("rows") is not None else shape.get("rows")
        )
        prof_cols = (
            prof.get("cols") if prof.get("cols") is not None else shape.get("cols")
        )
        prof_nulls = prof.get("total_nulls")
        if prof_nulls is None and isinstance(prof.get("columns"), list):
            prof_nulls = sum(
                int(c.get("null_count", 0))
                for c in prof["columns"]
                if isinstance(c, dict)
            )
        canonical_facts["rows"] = prof_rows
        canonical_facts["cols"] = prof_cols
        canonical_facts["total_nulls"] = prof_nulls
        canonical_facts["duplicate_rows"] = prof.get("duplicate_rows")

    if eda_env and eda_env.status in ("ok", "partial"):
        eda_res = eda_env.result
        canonical_facts["task_type"] = eda_res.get("task_type")
        canonical_facts["target_candidate"] = eda_res.get("target_candidate")

    # ── 3. Profiling vs. Quality/Anomaly row & null consistency ───────────────
    if (
        profiling_env
        and quality_env
        and profiling_env.status == "ok"
        and quality_env.status == "ok"
    ):
        prof_rows = canonical_facts.get("rows")
        qual_res = quality_env.result
        qual_ev = _extract_evidence_dict(quality_env)
        qual_rows = (
            qual_res.get("rows")
            if qual_res.get("rows") is not None
            else qual_ev.get("row_count")
        )
        if (
            prof_rows is not None
            and qual_rows is not None
            and int(prof_rows) != int(qual_rows)
        ):
            conflicts.append(
                {
                    "conflict_type": "profiling_vs_quality_row_count_mismatch",
                    "agents": [profiling_env.agent_name, quality_env.agent_name],
                    "deterministic_preferred": profiling_env.agent_name,
                    "values": {
                        profiling_env.agent_name: int(prof_rows),
                        quality_env.agent_name: int(qual_rows),
                    },
                    "resolution": (
                        f"Prefer ProfilerAgent row count ({prof_rows}) "
                        f"over {quality_env.agent_name} ({qual_rows})."
                    ),
                    "severity": "medium",
                }
            )
            adjusted[quality_env.agent_name] = _downgrade_confidence(
                adjusted[quality_env.agent_name], penalty=0.25
            )

        prof_nulls = canonical_facts.get("total_nulls")
        qual_nulls = (
            qual_res.get("total_nulls")
            if qual_res.get("total_nulls") is not None
            else qual_ev.get("null_count")
        )
        if (
            prof_nulls is not None
            and qual_nulls is not None
            and int(prof_nulls) != int(qual_nulls)
        ):
            conflicts.append(
                {
                    "conflict_type": "profiling_vs_quality_null_count_mismatch",
                    "agents": [profiling_env.agent_name, quality_env.agent_name],
                    "deterministic_preferred": profiling_env.agent_name,
                    "values": {
                        profiling_env.agent_name: int(prof_nulls),
                        quality_env.agent_name: int(qual_nulls),
                    },
                    "resolution": (
                        f"Prefer ProfilerAgent null count ({prof_nulls}) "
                        f"over {quality_env.agent_name} ({qual_nulls})."
                    ),
                    "severity": "medium",
                }
            )
            adjusted[quality_env.agent_name] = _downgrade_confidence(
                adjusted[quality_env.agent_name], penalty=0.25
            )

        prof_dups = canonical_facts.get("duplicate_rows")
        qual_dups = qual_res.get("duplicate_rows")
        if (
            prof_dups is not None
            and qual_dups is not None
            and int(prof_dups) != int(qual_dups)
        ):
            conflicts.append(
                {
                    "conflict_type": "profiling_vs_quality_duplicate_mismatch",
                    "agents": [profiling_env.agent_name, quality_env.agent_name],
                    "deterministic_preferred": profiling_env.agent_name,
                    "values": {
                        profiling_env.agent_name: int(prof_dups),
                        quality_env.agent_name: int(qual_dups),
                    },
                    "resolution": (
                        f"Prefer ProfilerAgent duplicate count ({prof_dups}) "
                        f"over {quality_env.agent_name} ({qual_dups})."
                    ),
                    "severity": "medium",
                }
            )
            adjusted[quality_env.agent_name] = _downgrade_confidence(
                adjusted[quality_env.agent_name], penalty=0.25
            )

    # ── 4. Deterministic EDA/Profiling vs. InsightAgent claims ────────────────
    if insights_env and insights_env.status in ("ok", "partial"):
        ins_res = insights_env.result
        claims = (
            ins_res.get("claims") if isinstance(ins_res.get("claims"), dict) else {}
        )
        narrative = " ".join(
            str(ins_res.get(k) or "")
            for k in ("findings", "executive_summary", "business_insights", "text")
        ).lower()

        # Check task_type claim contradiction
        det_task = str(canonical_facts.get("task_type") or "").lower()
        claimed_task = str(claims.get("task_type") or "").lower()
        if det_task in ("classification", "regression"):
            opposite = (
                "regression" if det_task == "classification" else "classification"
            )
            if (claimed_task and claimed_task != det_task) or (
                not claimed_task
                and re.search(rf"\b{opposite}\b", narrative)
                and not re.search(rf"\b{det_task}\b", narrative)
            ):
                observed_task = claimed_task or opposite
                conflicts.append(
                    {
                        "conflict_type": "statistics_vs_insights_task_type_mismatch",
                        "agents": [
                            eda_env.agent_name if eda_env else "EDAAgent",
                            insights_env.agent_name,
                        ],
                        "deterministic_preferred": (
                            eda_env.agent_name if eda_env else "EDAAgent"
                        ),
                        "expected": det_task,
                        "observed": observed_task,
                        "resolution": (
                            f"Prefer deterministic EDAAgent task_type='{det_task}' "
                            f"over InsightAgent claim '{observed_task}'."
                        ),
                        "severity": "high",
                    }
                )
                adjusted[insights_env.agent_name] = _downgrade_confidence(
                    adjusted[insights_env.agent_name], penalty=0.35
                )

        # Check target_candidate contradiction
        det_target = canonical_facts.get("target_candidate")
        claimed_target = claims.get("target_candidate")
        if (
            det_target
            and claimed_target
            and str(claimed_target).lower() != str(det_target).lower()
        ):
            conflicts.append(
                {
                    "conflict_type": "statistics_vs_insights_target_mismatch",
                    "agents": [
                        eda_env.agent_name if eda_env else "EDAAgent",
                        insights_env.agent_name,
                    ],
                    "deterministic_preferred": (
                        eda_env.agent_name if eda_env else "EDAAgent"
                    ),
                    "expected": det_target,
                    "observed": claimed_target,
                    "resolution": (
                        f"Prefer deterministic target_candidate='{det_target}' "
                        f"over InsightAgent claim '{claimed_target}'."
                    ),
                    "severity": "high",
                }
            )
            adjusted[insights_env.agent_name] = _downgrade_confidence(
                adjusted[insights_env.agent_name], penalty=0.35
            )

        # Check row count contradiction
        det_rows = canonical_facts.get("rows")
        claimed_rows = claims.get("rows")
        if (
            det_rows is not None
            and claimed_rows is not None
            and int(claimed_rows) != int(det_rows)
        ):
            conflicts.append(
                {
                    "conflict_type": "profiling_vs_insights_row_count_mismatch",
                    "agents": [
                        profiling_env.agent_name if profiling_env else "ProfilerAgent",
                        insights_env.agent_name,
                    ],
                    "deterministic_preferred": (
                        profiling_env.agent_name if profiling_env else "ProfilerAgent"
                    ),
                    "expected": int(det_rows),
                    "observed": int(claimed_rows),
                    "resolution": (
                        f"Prefer deterministic row count ({det_rows}) "
                        f"over InsightAgent claim ({claimed_rows})."
                    ),
                    "severity": "medium",
                }
            )
            adjusted[insights_env.agent_name] = _downgrade_confidence(
                adjusted[insights_env.agent_name], penalty=0.30
            )

        # Check zero-nulls claim when deterministic profiler found nulls
        det_nulls = canonical_facts.get("total_nulls")
        if det_nulls is not None and int(det_nulls) > 0:
            if claims.get("total_nulls") == 0 or re.search(
                r"\b(no missing values|zero nulls|0 missing)\b", narrative
            ):
                conflicts.append(
                    {
                        "conflict_type": "profiling_vs_insights_null_claim_mismatch",
                        "agents": [
                            (
                                profiling_env.agent_name
                                if profiling_env
                                else "ProfilerAgent"
                            ),
                            insights_env.agent_name,
                        ],
                        "deterministic_preferred": (
                            profiling_env.agent_name
                            if profiling_env
                            else "ProfilerAgent"
                        ),
                        "expected": int(det_nulls),
                        "observed": 0,
                        "resolution": (
                            f"Prefer deterministic total_nulls={det_nulls} "
                            "over InsightAgent 'no missing values' claim."
                        ),
                        "severity": "medium",
                    }
                )
                adjusted[insights_env.agent_name] = _downgrade_confidence(
                    adjusted[insights_env.agent_name], penalty=0.25
                )

    # ── 5. Determine overall coordination_status & warnings ───────────────────
    has_branch_failure = any(
        env.status in ("failed", "partial", "abstained") for env in envelopes
    )
    has_violations = bool(contract_violations)

    if conflicts or has_violations:
        coordination_status: CoordinationStatus = "conflict_flagged"
    elif has_branch_failure:
        coordination_status = "degraded_partial"
    else:
        coordination_status = "complete"

    for c in conflicts:
        review_warnings.append(f"[{c['conflict_type']}] {c['resolution']}")
    if has_violations:
        review_warnings.append(
            f"{len(contract_violations or [])} agent envelope contract violation(s) quarantined."
        )
    if has_branch_failure:
        failed_agents = [e.agent_name for e in envelopes if e.status != "ok"]
        review_warnings.append(
            f"Degraded execution: branch(es) {failed_agents} did not complete with status='ok'."
        )

    return ConflictResolutionReport(
        conflicts_detected=to_python_native(conflicts),
        adjusted_confidences=to_python_native(adjusted),
        coordination_status=coordination_status,
        review_warnings=review_warnings,
        canonical_facts=to_python_native(canonical_facts),
    )
