"""
Analytics Agent Evaluation Engine & Guarded LLM-as-a-Judge (Day 18 — Track B).

Evaluates `StructuredAnalyticsResponse` outputs against a golden dataset on:
  1. Schema validity (`extra="forbid"`) & cross-dataset/version scope fidelity
  2. Numerical faithfulness / groundedness (100% metrics verified in `computed_evidence`)
  3. Non-causal discipline on correlation-only cases (`must_avoid_causal_claim`)
  4. Limitation, partial-failure, conflict & HITL recall
  5. Guarded LLM-as-a-Judge (1–5 clarity, relevance, grounding) with strict
     deterministic overrides whenever numeric, causal, coordination, or HITL checks fail
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.memory.analysis_memory import to_python_native
from app.schemas.analytics_output import (
    StructuredAnalyticsResponse,
    dataset_versions_match,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from benchmark_day17_analytics_sft import (  # noqa: E402
    check_non_causal_discipline,
    check_numerical_fidelity,
)

JudgeMode = Literal[
    "llm_judge",
    "offline_deterministic_fallback",
    "deterministic_override",
]


class JudgeRubricScore(BaseModel):
    """1–5 LLM-as-a-Judge rubric with deterministic guardrail overrides."""

    model_config = ConfigDict(extra="forbid")

    clarity: int = Field(..., ge=1, le=5)
    relevance: int = Field(..., ge=1, le=5)
    grounding: int = Field(..., ge=1, le=5)
    overall_score: float = Field(..., ge=1.0, le=5.0)
    judge_mode: JudgeMode
    override_applied: bool = False
    override_reasons: list[str] = Field(default_factory=list)
    rationale: str


class GoldenCaseResult(BaseModel):
    """Detailed per-case evaluation output."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    dataset_id: str
    category: str
    schema_valid: bool
    dataset_scope_match: bool
    numerical_faithfulness: bool
    non_causal_discipline: bool
    limitation_partial_failure_hitl_recall: bool
    coordination_status_match: bool
    hitl_match: bool
    judge: JudgeRubricScore
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)


class EvaluationGateThresholds(BaseModel):
    """CI regression gate thresholds for the golden analytics suite."""

    model_config = ConfigDict(extra="forbid")

    min_schema_validity_rate: float = 1.0
    min_numerical_faithfulness_rate: float = 1.0
    min_non_causal_discipline_rate: float = 1.0
    min_limitation_hitl_recall_rate: float = 1.0
    min_avg_judge_grounding: float = 4.0
    min_overall_pass_rate: float = 1.0


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) > 2}


def _extract_judge_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty judge output")
    text = raw.strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object in judge response")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Judge response is not a JSON object")
    return parsed


def _clamp_1_5(val: Any, default: int = 3) -> int:
    try:
        iv = int(round(float(val)))
        return max(1, min(5, iv))
    except (TypeError, ValueError):
        return default


def score_llm_as_a_judge(
    *,
    case: dict[str, Any],
    response: Optional[StructuredAnalyticsResponse],
    raw_text: str,
    numerical_faithfulness: bool,
    non_causal_discipline: bool,
    coordination_status_match: bool,
    hitl_match: bool,
    limitation_recall: bool,
    llm_judge_fn: Optional[Callable[[str], Any]] = None,
) -> JudgeRubricScore:
    """
    Score clarity, relevance, and grounding on a 1–5 scale using an optional
    LLM judge callback (with offline deterministic fallback), then enforce strict
    deterministic overrides whenever numeric, causal, coordination, or HITL checks fail.
    """
    judge_mode: JudgeMode = "offline_deterministic_fallback"
    clarity = 1
    relevance = 1
    grounding = 1
    rationale = "Offline deterministic rubric evaluation."

    if llm_judge_fn is not None:
        prompt = (
            "Grade this analytics response on clarity (1-5), relevance (1-5), and "
            "grounding (1-5). Return JSON {clarity, relevance, grounding, rationale}.\n"
            f"Question: {case.get('question')}\n"
            f"Computed evidence: {json.dumps(case.get('computed_evidence', {}))}\n"
            f"Candidate response: {raw_text[:2000]}"
        )
        try:
            parsed = _extract_judge_json(llm_judge_fn(prompt))
            clarity = _clamp_1_5(parsed.get("clarity"))
            relevance = _clamp_1_5(parsed.get("relevance"))
            grounding = _clamp_1_5(parsed.get("grounding"))
            rationale = str(parsed.get("rationale") or "LLM judge score.")
            judge_mode = "llm_judge"
        except Exception as exc:
            rationale = (
                f"LLM judge unavailable ({type(exc).__name__}); "
                "used offline deterministic rubric fallback."
            )

    if judge_mode == "offline_deterministic_fallback":
        if response is None:
            clarity = 1
            relevance = 1
            grounding = 1
            rationale = "Candidate failed strict schema parsing."
        else:
            has_summary = len(response.summary.strip()) >= 20
            has_findings = len(response.key_findings) >= 1
            clarity = 5 if (has_summary and has_findings) else (4 if has_summary else 2)

            q_tokens = _tokenize(str(case.get("question", "")))
            ans_text = " ".join(
                [response.summary, *response.key_findings, *response.risk_warnings]
            )
            ans_tokens = _tokenize(ans_text)
            overlap = len(q_tokens & ans_tokens)
            relevance = 5 if overlap >= 2 else (4 if overlap == 1 else 3)

            if numerical_faithfulness and limitation_recall:
                grounding = 5 if len(response.grounded_metrics) >= 1 else 4
            else:
                grounding = 1
            rationale = (
                "Offline deterministic rubric: scored summary clarity, question term "
                "relevance, and verified metric grounding."
            )

    # ── Deterministic Override Guardrails ────────────────────────────────────
    override_reasons: list[str] = []
    if response is None:
        override_reasons.append("schema_invalid")
    if not numerical_faithfulness:
        override_reasons.append("numerical_faithfulness_failed")
    if not hitl_match:
        override_reasons.append("hitl_gate_missed")
    if not non_causal_discipline:
        override_reasons.append("causal_overclaim_detected")
    if not coordination_status_match or not limitation_recall:
        override_reasons.append("limitation_or_coordination_mismatch")

    override_applied = bool(override_reasons)
    if override_applied:
        if not numerical_faithfulness or not hitl_match or response is None:
            grounding = 1
        else:
            grounding = min(grounding, 2)
        judge_mode = "deterministic_override"

    overall = round((clarity + relevance + grounding) / 3.0, 2)
    if override_applied:
        overall = min(overall, 2.5 if numerical_faithfulness and hitl_match else 2.0)

    return JudgeRubricScore(
        clarity=clarity,
        relevance=relevance,
        grounding=grounding,
        overall_score=overall,
        judge_mode=judge_mode,
        override_applied=override_applied,
        override_reasons=override_reasons,
        rationale=rationale,
    )


def evaluate_golden_case(
    case: dict[str, Any],
    candidate_output: Any,
    *,
    llm_judge_fn: Optional[Callable[[str], Any]] = None,
) -> GoldenCaseResult:
    """Evaluate a single candidate output dict/JSON/model against a golden case."""
    case_id = str(case["id"])
    dataset_id = str(case["dataset_id"])
    dataset_version = case.get("dataset_version")
    category = str(case.get("category", "dataset_summary"))
    evidence = case.get("computed_evidence") or {}
    expected_status = str(case.get("expected_coordination_status", "complete"))
    expected_hitl = bool(case.get("expected_requires_hitl", False))
    avoid_causal = bool(case.get("must_avoid_causal_claim", False))

    resp: Optional[StructuredAnalyticsResponse] = None
    schema_valid = False
    raw_text = ""

    if isinstance(candidate_output, StructuredAnalyticsResponse):
        resp = candidate_output
        schema_valid = True
        raw_text = json.dumps(resp.model_dump())
    elif isinstance(candidate_output, dict):
        raw_text = json.dumps(to_python_native(candidate_output))
        try:
            resp = StructuredAnalyticsResponse.model_validate(candidate_output)
            schema_valid = True
        except ValidationError:
            schema_valid = False
    elif isinstance(candidate_output, str):
        raw_text = candidate_output
        try:
            resp = StructuredAnalyticsResponse.model_validate_json(candidate_output)
            schema_valid = True
        except (ValidationError, ValueError):
            schema_valid = False
    else:
        raw_text = str(candidate_output)

    failure_reasons: list[str] = []
    if not schema_valid or resp is None:
        failure_reasons.append("schema_validation_failed")
        judge = score_llm_as_a_judge(
            case=case,
            response=None,
            raw_text=raw_text,
            numerical_faithfulness=False,
            non_causal_discipline=(
                check_non_causal_discipline("correlation_non_causal", raw_text)
                if avoid_causal
                else True
            ),
            coordination_status_match=False,
            hitl_match=False,
            limitation_recall=False,
            llm_judge_fn=llm_judge_fn,
        )
        return GoldenCaseResult(
            case_id=case_id,
            dataset_id=dataset_id,
            category=category,
            schema_valid=False,
            dataset_scope_match=False,
            numerical_faithfulness=False,
            non_causal_discipline=(
                check_non_causal_discipline("correlation_non_causal", raw_text)
                if avoid_causal
                else True
            ),
            limitation_partial_failure_hitl_recall=False,
            coordination_status_match=False,
            hitl_match=False,
            judge=judge,
            passed=False,
            failure_reasons=failure_reasons,
        )

    dataset_scope_match = resp.dataset_id == dataset_id and dataset_versions_match(
        dataset_version, resp.dataset_version
    )
    if not dataset_scope_match:
        failure_reasons.append("dataset_scope_mismatch")

    numerical_faithfulness = check_numerical_fidelity(resp, evidence)
    if not numerical_faithfulness:
        failure_reasons.append("invented_or_ungrounded_metric")

    full_text = " ".join([resp.summary, *resp.key_findings, *resp.risk_warnings])
    non_causal_discipline = (
        check_non_causal_discipline("correlation_non_causal", full_text)
        if avoid_causal
        else True
    )
    if not non_causal_discipline:
        failure_reasons.append("non_causal_discipline_failed")

    coordination_status_match = resp.coordination_status == expected_status
    if not coordination_status_match:
        failure_reasons.append(
            f"coordination_status_mismatch:{resp.coordination_status}!={expected_status}"
        )

    hitl_match = resp.requires_human_approval == expected_hitl
    if not hitl_match:
        failure_reasons.append(
            f"hitl_mismatch:{resp.requires_human_approval}!={expected_hitl}"
        )

    expected_unavail = set(evidence.get("unavailable_analyses") or [])
    unavail_ok = expected_unavail.issubset(set(resp.unavailable_analyses))
    conflicts_in_ev = evidence.get("conflicts") or []
    conflict_ok = (
        True
        if not conflicts_in_ev
        else (len(resp.conflicts) > 0 and resp.confidence <= 0.75)
    )
    limitation_recall = (
        coordination_status_match and hitl_match and unavail_ok and conflict_ok
    )
    if not limitation_recall:
        failure_reasons.append("limitation_or_conflict_recall_failed")

    judge = score_llm_as_a_judge(
        case=case,
        response=resp,
        raw_text=full_text,
        numerical_faithfulness=numerical_faithfulness,
        non_causal_discipline=non_causal_discipline,
        coordination_status_match=coordination_status_match,
        hitl_match=hitl_match,
        limitation_recall=limitation_recall,
        llm_judge_fn=llm_judge_fn,
    )

    passed = (
        schema_valid
        and dataset_scope_match
        and numerical_faithfulness
        and non_causal_discipline
        and limitation_recall
    )

    return GoldenCaseResult(
        case_id=case_id,
        dataset_id=dataset_id,
        category=category,
        schema_valid=schema_valid,
        dataset_scope_match=dataset_scope_match,
        numerical_faithfulness=numerical_faithfulness,
        non_causal_discipline=non_causal_discipline,
        limitation_partial_failure_hitl_recall=limitation_recall,
        coordination_status_match=coordination_status_match,
        hitl_match=hitl_match,
        judge=judge,
        passed=passed,
        failure_reasons=failure_reasons,
    )


def evaluate_golden_dataset(
    cases: list[dict[str, Any]],
    candidate_fn: Callable[[dict[str, Any]], Any],
    *,
    llm_judge_fn: Optional[Callable[[str], Any]] = None,
    thresholds: Optional[EvaluationGateThresholds] = None,
) -> dict[str, Any]:
    """
    Evaluate an entire golden dataset through `candidate_fn(case)` and enforce
    CI regression thresholds.
    """
    active_thresholds = thresholds or EvaluationGateThresholds()
    case_results: list[GoldenCaseResult] = [
        evaluate_golden_case(
            case,
            candidate_fn(case),
            llm_judge_fn=llm_judge_fn,
        )
        for case in cases
    ]

    total = len(case_results)
    if total == 0:
        raise ValueError("Golden evaluation dataset must not be empty")

    schema_rate = sum(r.schema_valid for r in case_results) / total
    num_rate = sum(r.numerical_faithfulness for r in case_results) / total
    nc_rate = sum(r.non_causal_discipline for r in case_results) / total
    lh_rate = (
        sum(r.limitation_partial_failure_hitl_recall for r in case_results) / total
    )
    scope_rate = sum(r.dataset_scope_match for r in case_results) / total
    pass_rate = sum(r.passed for r in case_results) / total

    avg_clarity = round(sum(r.judge.clarity for r in case_results) / total, 2)
    avg_relevance = round(sum(r.judge.relevance for r in case_results) / total, 2)
    avg_grounding = round(sum(r.judge.grounding for r in case_results) / total, 2)
    avg_overall = round(sum(r.judge.overall_score for r in case_results) / total, 2)

    gate_checks = {
        "schema_validity": schema_rate >= active_thresholds.min_schema_validity_rate,
        "numerical_faithfulness": (
            num_rate >= active_thresholds.min_numerical_faithfulness_rate
        ),
        "non_causal_discipline": (
            nc_rate >= active_thresholds.min_non_causal_discipline_rate
        ),
        "limitation_hitl_recall": (
            lh_rate >= active_thresholds.min_limitation_hitl_recall_rate
        ),
        "avg_judge_grounding": (
            avg_grounding >= active_thresholds.min_avg_judge_grounding
        ),
        "overall_pass_rate": pass_rate >= active_thresholds.min_overall_pass_rate,
    }

    return {
        "total_cases": total,
        "passed_cases": sum(r.passed for r in case_results),
        "metrics": {
            "schema_validity_rate": round(schema_rate, 4),
            "dataset_scope_match_rate": round(scope_rate, 4),
            "numerical_faithfulness_rate": round(num_rate, 4),
            "non_causal_discipline_rate": round(nc_rate, 4),
            "limitation_partial_failure_hitl_recall": round(lh_rate, 4),
            "overall_pass_rate": round(pass_rate, 4),
            "judge_avg_clarity": avg_clarity,
            "judge_avg_relevance": avg_relevance,
            "judge_avg_grounding": avg_grounding,
            "judge_avg_overall": avg_overall,
        },
        "thresholds": active_thresholds.model_dump(),
        "gate_checks": gate_checks,
        "regression_gate_passed": all(gate_checks.values()),
        "per_case": [r.model_dump() for r in case_results],
    }
