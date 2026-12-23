"""
Day 16 (Track B: Structured Outputs & Reliable LLM Responses) Benchmark Script.

Runs and records results across 5 verification scenarios:
  1. Clean structured output validation on a sample dataset (dataset_id + dataset_version)
  2. Malformed JSON & missing-field bounded repair retry (repaired_json)
  3. Exhausted-retry / offline deterministic fallback (deterministic_fallback)
  4. Partial-failure (degraded_partial) & conflict (conflict_flagged) preservation
  5. Cross-dataset leakage & DataFrame rejection + end-to-end HITL parity

Saves results to `<repo_root>/scratch/benchmark_day16_analytics_results.json`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.memory.analysis_memory import AnalysisMemory  # noqa: E402
from app.orchestration.structured_output import (  # noqa: E402
    parse_and_validate_analytics_output,
)
from app.orchestration.subgraphs import (  # noqa: E402
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import (  # noqa: E402
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from app.schemas.analytics_output import StructuredAnalyticsResponse  # noqa: E402


def _create_sample_csv(tmp_dir: Path) -> Path:
    np.random.seed(16)
    n = 36
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [24.0 + (i % 15) for i in range(n - 2)] + [None, 128.0],
            "Fare": [round(15.0 + i * 1.4, 2) for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    path = tmp_dir / "titanic_day16_bench.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    started = time.perf_counter()
    results: dict = {
        "benchmark": "Day 16 — Structured Outputs & Reliable LLM Responses",
        "scenarios": {},
    }

    profile_stub = {
        "shape": {"rows": 36, "cols": 5},
        "rows": 36,
        "cols": 5,
        "duplicate_rows": 0,
        "memory_mb": 0.02,
    }
    eda_stub = {
        "task_type": "classification",
        "target_candidate": "Survived",
        "skewed_columns": [{"column": "Age", "skewness": 2.4}],
    }
    anom_stub = {"iqr": {"Age": {"count": 1}}, "isolation_forest": {"count": 2}}

    # Scenario 1: Clean fenced JSON parse & version normalization
    clean_payload = {
        "dataset_id": "ds_day16",
        "dataset_version": 0,
        "coordination_status": "complete",
        "summary": "Dataset ds_day16 v0 contains 36 rows targeting Survived.",
        "grounded_metrics": [
            {"metric_name": "row_count", "value": 36, "source_agent": "profiler"},
            {
                "metric_name": "target_candidate",
                "value": "Survived",
                "source_agent": "eda",
                "column": "Survived",
            },
        ],
        "key_findings": ["36 rows profiled; binary target Survived."],
        "risk_warnings": [],
        "unavailable_analyses": [],
        "conflicts": [],
        "confidence": 0.9,
        "requires_human_approval": False,
    }
    s1_resp, s1_errs = parse_and_validate_analytics_output(
        f"```json\n{json.dumps(clean_payload)}\n```",
        dataset_id="ds_day16",
        dataset_version="v0",
        profile_result=profile_stub,
        eda_result=eda_stub,
        anomaly_result=anom_stub,
    )
    results["scenarios"]["1_clean_structured"] = {
        "passed": s1_resp.parse_mode == "llm_structured" and len(s1_errs) == 0,
        "parse_mode": s1_resp.parse_mode,
        "dataset_version": s1_resp.dataset_version,
        "confidence": s1_resp.confidence,
    }

    # Scenario 2: Bounded repair retry
    def _repair_once(broken, errors, attempt):
        return json.dumps({**clean_payload, "dataset_version": "v0"})

    s2_resp, s2_errs = parse_and_validate_analytics_output(
        "{invalid json",
        dataset_id="ds_day16",
        dataset_version=0,
        profile_result=profile_stub,
        llm_repair_fn=_repair_once,
        max_retries=2,
    )
    results["scenarios"]["2_bounded_repair_retry"] = {
        "passed": s2_resp.parse_mode == "repaired_json"
        and s2_resp.repair_attempts == 1,
        "parse_mode": s2_resp.parse_mode,
        "repair_attempts": s2_resp.repair_attempts,
        "validation_errors_recorded": len(s2_errs),
    }

    # Scenario 3: Offline / exhausted fallback
    s3_resp, s3_errs = parse_and_validate_analytics_output(
        "corrupt prose only",
        dataset_id="ds_day16",
        dataset_version=0,
        profile_result=profile_stub,
        eda_result=eda_stub,
        anomaly_result=anom_stub,
        llm_repair_fn=lambda _p: "still invalid",
        max_retries=2,
    )
    results["scenarios"]["3_deterministic_fallback"] = {
        "passed": (
            s3_resp.parse_mode == "deterministic_fallback"
            and s3_resp.repair_attempts == 2
            and len(s3_resp.grounded_metrics) >= 3
        ),
        "parse_mode": s3_resp.parse_mode,
        "repair_attempts": s3_resp.repair_attempts,
        "grounded_metrics_count": len(s3_resp.grounded_metrics),
        "validation_errors_recorded": len(s3_errs),
    }

    # Scenario 4: Partial failure + conflict preservation via subgraph
    class _BrokenEDA:
        def analyze(self, df):
            raise RuntimeError("Simulated EDA failure")

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = _create_sample_csv(Path(tmp))
        sub_res = run_parallel_analysis_subgraph(
            session_id="bench-day16-partial",
            dataset_id="ds_day16",
            file_path=str(csv_path),
            dataset_version=0,
            toolkit=ParallelAnalysisToolkit(eda_service=_BrokenEDA()),
            checkpointer=MemorySaver(),
        )
        so4 = sub_res["structured_output"]
        results["scenarios"]["4_partial_failure_degradation"] = {
            "passed": (
                sub_res["status"] == "partial"
                and so4["coordination_status"] == "degraded_partial"
                and "eda" in so4["unavailable_analyses"]
            ),
            "coordination_status": so4["coordination_status"],
            "unavailable_analyses": so4["unavailable_analyses"],
            "parse_mode": so4["parse_mode"],
            "confidence": so4["confidence"],
        }

        # Scenario 5: Cross-dataset leakage / DataFrame rejection & HITL parity
        df_leak_rejected = False
        try:
            StructuredAnalyticsResponse(
                dataset_id="ds_day16",
                coordination_status="complete",
                summary="bad",
                conflicts=[{"df": pd.DataFrame({"x": [1]})}],
                confidence=0.9,
                requires_human_approval=False,
                parse_mode="llm_structured",
                repair_attempts=0,
            )
        except ValidationError:
            df_leak_rejected = True

        s5_leak, s5_errs = parse_and_validate_analytics_output(
            json.dumps({**clean_payload, "dataset_id": "ds_other"}),
            dataset_id="ds_day16",
            dataset_version=0,
            profile_result=profile_stub,
        )

        runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(), checkpointer=MemorySaver()
        )
        hitl_pause = run_workflow_turn(
            session_id="bench-day16-hitl",
            question="Drop rows with missing Age",
            dataset_id="ds_day16",
            file_path=str(csv_path),
            file_type="csv",
            user_id="bench-user",
            runner=runner,
        )
        hitl_resume = resume_workflow_turn(
            thread_id=hitl_pause["thread_id"],
            decision="approved",
            user_id="bench-user",
            runner=runner,
        )
        results["scenarios"]["5_leakage_and_hitl_parity"] = {
            "passed": (
                df_leak_rejected
                and s5_leak.dataset_id == "ds_day16"
                and any(e["error_type"] == "dataset_id_mismatch" for e in s5_errs)
                and hitl_pause["status"] == "pending_approval"
                and hitl_resume["status"] == "completed"
                and hitl_resume["dataset_version"] == 1
            ),
            "df_leak_rejected": df_leak_rejected,
            "cross_dataset_rejected": any(
                e["error_type"] == "dataset_id_mismatch" for e in s5_errs
            ),
            "hitl_resumed_version": hitl_resume["dataset_version"],
        }

    results["all_passed"] = all(
        item["passed"] for item in results["scenarios"].values()
    )
    results["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)

    out_path = REPO_ROOT / "scratch" / "benchmark_day16_analytics_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    if not results["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
