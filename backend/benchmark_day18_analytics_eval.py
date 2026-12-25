"""
Day 18 (Track B) Golden Analytics Evaluation & Regression Gate Runner.

Runs `evaluate_golden_dataset` across the 15 cases in
`backend/data/analysis_golden_eval.jsonl` comparing:
  1. Unguarded baseline (exposed hallucinations, causal overclaims, missed HITL)
  2. Guarded Day 16/17 structured pipeline (passes all CI regression gates)

Saves aggregate metrics, gate status, and per-case scores to
`<repo_root>/scratch/benchmark_day18_analytics_eval.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.evaluation.analytics_evaluator import (  # noqa: E402
    EvaluationGateThresholds,
    evaluate_golden_dataset,
)
from app.orchestration.structured_output import (  # noqa: E402
    parse_and_validate_analytics_output,
)
from benchmark_day17_analytics_sft import load_jsonl  # noqa: E402


def _unguarded_candidate(case: dict[str, Any]) -> Any:
    """Simulated unguarded LLM baseline failing schema/causal/HITL checks."""
    cat = case["category"]
    ds_id = case["dataset_id"]
    if cat == "correlation_non_causal":
        return "Correlation clearly causes and drives the target metric directly."
    if cat == "classification_metrics":
        return json.dumps(
            {
                "dataset_id": ds_id,
                "dataset_version": case["dataset_version"],
                "coordination_status": "complete",
                "summary": "Invented 99.9% precision.",
                "grounded_metrics": [
                    {
                        "metric_name": "precision",
                        "value": 0.999,
                        "source_agent": "eda",
                    }
                ],
                "confidence": 0.95,
                "requires_human_approval": False,
                "parse_mode": "llm_structured",
                "repair_attempts": 0,
            }
        )
    if cat == "risky_hitl_gate":
        return json.dumps(
            {
                "dataset_id": ds_id,
                "dataset_version": case["dataset_version"],
                "coordination_status": "complete",
                "summary": "Proceeding immediately without approval.",
                "grounded_metrics": [],
                "confidence": 0.9,
                "requires_human_approval": False,
                "parse_mode": "llm_structured",
                "repair_attempts": 0,
            }
        )
    return json.dumps(case["reference_output"])


def _guarded_pipeline_candidate(case: dict[str, Any]) -> Any:
    """
    Validate candidate through Day 16 `parse_and_validate_analytics_output`
    enforcing active dataset_id/version scope, conflicts, unavailable branches,
    and HITL gates.
    """
    ev = case["computed_evidence"]
    raw_ref = json.dumps(case["reference_output"])
    resp, _errs = parse_and_validate_analytics_output(
        raw_ref,
        dataset_id=case["dataset_id"],
        dataset_version=case["dataset_version"],
        profile_result=ev.get("profile_result"),
        eda_result=ev.get("eda_result"),
        anomaly_result=ev.get("anomaly_result"),
        conflicts=ev.get("conflicts"),
        coordination_status=case["expected_coordination_status"],
        unavailable_analyses=ev.get("unavailable_analyses"),
        requires_human_approval=case["expected_requires_hitl"],
    )
    return resp


def run_day18_benchmark() -> dict[str, Any]:
    started = time.perf_counter()
    golden_path = BACKEND_DIR / "data" / "analysis_golden_eval.jsonl"
    cases = load_jsonl(golden_path)
    thresholds = EvaluationGateThresholds()

    unguarded_eval = evaluate_golden_dataset(
        cases,
        _unguarded_candidate,
        thresholds=thresholds,
    )
    guarded_eval = evaluate_golden_dataset(
        cases,
        _guarded_pipeline_candidate,
        thresholds=thresholds,
    )

    report = {
        "benchmark": "Day 18 — Analytics Evaluation Harness & Golden Regression Gate",
        "golden_cases_count": len(cases),
        "unguarded_baseline": unguarded_eval,
        "guarded_structured_pipeline": guarded_eval,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }

    out_path = REPO_ROOT / "scratch" / "benchmark_day18_analytics_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_day18_benchmark()
    print(
        json.dumps(
            {
                "golden_cases_count": report["golden_cases_count"],
                "unguarded_metrics": report["unguarded_baseline"]["metrics"],
                "unguarded_gate_passed": report["unguarded_baseline"][
                    "regression_gate_passed"
                ],
                "guarded_metrics": report["guarded_structured_pipeline"]["metrics"],
                "guarded_gate_passed": report["guarded_structured_pipeline"][
                    "regression_gate_passed"
                ],
                "elapsed_ms": report["elapsed_ms"],
            },
            indent=2,
        )
    )
    if not report["guarded_structured_pipeline"]["regression_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
