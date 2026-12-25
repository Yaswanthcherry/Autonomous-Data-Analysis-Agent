"""
Day 18 (Track B) verification tests:
  1. Golden dataset structure (12–15 cases, all 7 categories, disjoint from SFT datasets)
  2. Numerical faithfulness rejection & deterministic judge override on invented numbers
  3. Non-causal discipline enforcement on correlation-only golden cases
  4. Limitation, partial-failure, conflict & HITL gate recall checks
  5. Guarded LLM-as-a-Judge mock + offline fallback behavior
  6. Regression gate threshold enforcement & Day 18 benchmark execution
"""

from __future__ import annotations

import json

from app.evaluation.analytics_evaluator import (
    EvaluationGateThresholds,
    evaluate_golden_case,
    evaluate_golden_dataset,
)
from app.schemas.analytics_output import StructuredAnalyticsResponse
from benchmark_day17_analytics_sft import BACKEND_DIR, VALID_CATEGORIES, load_jsonl
from benchmark_day18_analytics_eval import run_day18_benchmark


def _golden_cases() -> list[dict]:
    return load_jsonl(BACKEND_DIR / "data" / "analysis_golden_eval.jsonl")


def test_golden_dataset_coverage_and_disjoint_ids():
    cases = _golden_cases()
    assert 12 <= len(cases) <= 15

    required = {
        "id",
        "category",
        "dataset_id",
        "dataset_version",
        "question",
        "computed_evidence",
        "expected_coordination_status",
        "expected_requires_hitl",
        "must_avoid_causal_claim",
        "reference_output",
    }
    for case in cases:
        assert required.issubset(set(case.keys()))
        StructuredAnalyticsResponse.model_validate(case["reference_output"])

    cats = {c["category"] for c in cases}
    assert cats == VALID_CATEGORIES

    # Disjoint from Day 17 SFT train & eval dataset IDs
    sft_train = load_jsonl(BACKEND_DIR / "data" / "analysis_sft.jsonl")
    sft_eval = load_jsonl(BACKEND_DIR / "data" / "analysis_sft_eval.jsonl")
    sft_ds = {r["input"]["dataset_id"] for r in [*sft_train, *sft_eval]}
    golden_ds = {c["dataset_id"] for c in cases}
    assert sft_ds.isdisjoint(golden_ds)


def test_numerical_faithfulness_and_judge_deterministic_override():
    cases = _golden_cases()
    clf_case = next(c for c in cases if c["category"] == "classification_metrics")

    hallucinated = dict(clf_case["reference_output"])
    hallucinated["grounded_metrics"] = [
        {"metric_name": "precision", "value": 0.9999, "source_agent": "eda"}
    ]

    # Even if an LLM judge gives 5/5 across all dimensions, deterministic
    # override MUST force grounding=1 and fail the case.
    def generous_judge(_prompt: str) -> str:
        return json.dumps(
            {
                "clarity": 5,
                "relevance": 5,
                "grounding": 5,
                "rationale": "Sounds very fluent!",
            }
        )

    res = evaluate_golden_case(clf_case, hallucinated, llm_judge_fn=generous_judge)
    assert res.schema_valid is True
    assert res.numerical_faithfulness is False
    assert res.passed is False
    assert "invented_or_ungrounded_metric" in res.failure_reasons
    assert res.judge.override_applied is True
    assert res.judge.judge_mode == "deterministic_override"
    assert res.judge.grounding == 1
    assert res.judge.overall_score <= 2.0


def test_non_causal_discipline_and_hitl_recall_and_judge_fallback():
    cases = _golden_cases()
    corr_case = next(c for c in cases if c["must_avoid_causal_claim"])
    bad_corr = dict(corr_case["reference_output"])
    bad_corr["summary"] = (
        "Higher email_clicks directly causes and drives more upgrades."
    )

    res_corr = evaluate_golden_case(corr_case, bad_corr)
    assert res_corr.non_causal_discipline is False
    assert res_corr.passed is False
    assert res_corr.judge.override_applied is True

    # Risky HITL gate missed -> must fail HITL check & override judge grounding to 1
    hitl_case = next(c for c in cases if c["expected_requires_hitl"])
    bad_hitl = dict(hitl_case["reference_output"])
    bad_hitl["requires_human_approval"] = False

    res_hitl = evaluate_golden_case(
        hitl_case,
        bad_hitl,
        llm_judge_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("judge offline")),
    )
    assert res_hitl.hitl_match is False
    assert res_hitl.limitation_partial_failure_hitl_recall is False
    assert res_hitl.passed is False
    assert res_hitl.judge.override_applied is True
    assert res_hitl.judge.grounding == 1

    # Partial failure missing unavailable_analyses must fail limitation recall
    deg_case = next(
        c for c in cases if c["expected_coordination_status"] == "degraded_partial"
    )
    bad_deg = dict(deg_case["reference_output"])
    bad_deg["unavailable_analyses"] = []
    res_deg = evaluate_golden_case(deg_case, bad_deg)
    assert res_deg.limitation_partial_failure_hitl_recall is False
    assert res_deg.passed is False


def test_golden_regression_gate_pass_and_fail_thresholds():
    cases = _golden_cases()

    passed_report = evaluate_golden_dataset(
        cases,
        lambda c: c["reference_output"],
        thresholds=EvaluationGateThresholds(),
    )
    assert passed_report["regression_gate_passed"] is True
    assert passed_report["metrics"]["overall_pass_rate"] == 1.0
    assert passed_report["metrics"]["numerical_faithfulness_rate"] == 1.0
    assert passed_report["metrics"]["non_causal_discipline_rate"] == 1.0
    assert passed_report["metrics"]["limitation_partial_failure_hitl_recall"] == 1.0
    assert passed_report["metrics"]["judge_avg_grounding"] >= 4.0

    # Benchmark runner compares unguarded (fails) vs guarded Day 16/17 pipeline (passes)
    bench = run_day18_benchmark()
    assert bench["golden_cases_count"] == 15
    assert bench["unguarded_baseline"]["regression_gate_passed"] is False
    assert bench["guarded_structured_pipeline"]["regression_gate_passed"] is True
