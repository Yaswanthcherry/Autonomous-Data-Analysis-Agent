"""
Day 25 (Track B: Advanced Agent Reliability) Benchmark & Verification Script.

Measures:
  1. Per-worker `timeout_seconds` termination & recovery across bounded retries
  2. Fail-fast zero-retry exclusion for `PermissionError`, `FileNotFoundError`,
     `ValueError`, and `SecurityViolationError` (`NON_RETRYABLE_EXCEPTIONS` before `OSError`)
  3. Unified `run_with_envelope(...)` validation across `PlannerAgent`, `MLAgent`,
     `VisualizationAgent`, and `ReportAgent`
  4. Parallel subgraph mixed partial-failure (`3/4` -> `status="partial"`) vs.
     total deterministic failure (`status="failed"`) aggregation
  5. Backend in-node HITL guard (`approval_decision == "approved"`)

Saves results to `<repo_root>/scratch/benchmark_day25_reliability.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.insight_agent import InsightAgent  # noqa: E402
from agents.ml_agent import MLAgent  # noqa: E402
from agents.planner_agent import PlannerAgent  # noqa: E402
from agents.report_agent import ReportAgent  # noqa: E402
from agents.schemas import (  # noqa: E402
    MLInput,
    PlannerInput,
    ReportInput,
    VisualizationInput,
)
from agents.visualization_agent import VisualizationAgent  # noqa: E402
from app.memory.analysis_memory import AnalysisMemory  # noqa: E402
from app.orchestration.checkpointing import MemorySaver  # noqa: E402
from app.orchestration.contracts import AgentMessageEnvelope  # noqa: E402
from app.orchestration.retry_policy import (  # noqa: E402
    SecurityViolationError,
    execute_with_bounded_retry,
)
from app.orchestration.subgraphs import (  # noqa: E402
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import AnalysisWorkflowRunner  # noqa: E402
from services.anomaly_detector import AnomalyDetector  # noqa: E402
from services.data_profiler import DataProfiler  # noqa: E402
from services.eda_service import EDAService  # noqa: E402

SCRATCH_OUTPUT_PATH = REPO_ROOT / "scratch" / "benchmark_day25_reliability.json"


def _offline_insight_agent() -> InsightAgent:
    class _OfflineInsight(InsightAgent):
        def generate(self, *args, **kwargs):
            return {
                "executive_summary": "Deterministic summary.",
                "findings": "Offline findings synthesized cleanly.",
                "recommendations": ["Inspect missing values."],
            }

    return _OfflineInsight()


def run_benchmark() -> dict[str, Any]:
    # 1. Worker timeout recovery benchmark (attempt 1 hangs > 0.05s, attempt 2 succeeds)
    calls = {"timeout_recovery": 0}

    def _flaky_slow():
        calls["timeout_recovery"] += 1
        if calls["timeout_recovery"] == 1:
            time.sleep(0.25)
        return "recovered_ok"

    t_res, t_events, t_err = execute_with_bounded_retry(
        "timeout_probe",
        _flaky_slow,
        max_retries=1,
        base_delay_seconds=0.01,
        timeout_seconds=0.05,
    )

    # 2. Non-retryable fail-fast checks (must execute exactly 1 attempt each)
    non_retry_results: dict[str, dict[str, Any]] = {}
    for label, exc_to_raise, expected_cat in (
        ("permission_error", PermissionError("forbidden_ds"), "auth_scope"),
        ("file_not_found", FileNotFoundError("missing.csv"), "validation"),
        ("value_error", ValueError("invalid_column"), "validation"),
        (
            "security_block",
            SecurityViolationError("prompt_injection"),
            "security_blocked",
        ),
    ):
        cnt = {"n": 0}

        def _raise_once(e=exc_to_raise, c=cnt):
            c["n"] += 1
            raise e

        _v, ev, err = execute_with_bounded_retry(
            label,
            _raise_once,
            max_retries=3,
            base_delay_seconds=0.01,
        )
        non_retry_results[label] = {
            "attempts": cnt["n"],
            "retry_events_len": len(ev),
            "retryable_flag": ev[0]["retryable"] if ev else None,
            "error_category": (err or {}).get("error_category"),
            "expected_category": expected_cat,
            "fail_fast_ok": (
                cnt["n"] == 1
                and err is not None
                and err.get("error_category") == expected_cat
                and ev[0]["retryable"] is False
            ),
        }

    # 3. Unified worker contracts across Planner, ML, Visualization & Report agents
    rng = np.random.default_rng(25)
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 65, size=60).astype(float),
            "income": rng.normal(50000, 10000, size=60),
            "target": rng.choice([0, 1], size=60),
        }
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        csv_path = tmp_path / "ds_rel.csv"
        df.to_csv(csv_path, index=False)

        plan_env = PlannerAgent().run_with_envelope(
            df,
            PlannerInput(file_path=str(csv_path), file_type="csv", job_id="job-rel"),
            dataset_id="ds_rel",
            dataset_version=1,
        )
        viz_env = VisualizationAgent().run_with_envelope(
            df,
            {"correlation_matrix": {}},
            VisualizationInput(
                job_id="job-rel",
                task_type="classification",
                target_column="target",
            ),
            dataset_id="ds_rel",
            dataset_version=1,
        )
        ml_env = MLAgent().run_with_envelope(
            df,
            MLInput(
                job_id="job-rel", task_type="classification", target_column="target"
            ),
            dataset_id="ds_rel",
            dataset_version=1,
        )
        rep_env = ReportAgent().run_with_envelope(
            profile={"shape": {"rows": 60, "cols": 3}},
            cleaning={},
            eda={"task_type": "classification"},
            model_results=[],
            findings="Validated classification target.",
            feature_recs="Scale income.",
            insights="Age and income summarized.",
            summary="Day 25 summary.",
            input_=ReportInput(job_id="job-rel", output_dir=str(tmp_path / "reports")),
            dataset_id="ds_rel",
            dataset_version=1,
        )
        bad_ml_env = MLAgent().run_with_envelope(
            df,
            MLInput(
                job_id="job-rel",
                task_type="classification",
                target_column="nonexistent",
            ),
            dataset_id="ds_rel",
            dataset_version=1,
        )

        # Validate every envelope via strict Pydantic contract
        for env in (plan_env, viz_env, ml_env, rep_env, bad_ml_env):
            AgentMessageEnvelope.model_validate(env.model_dump())

        # 4. Parallel subgraph partial timeout (EDA stalls > 0.6s) vs total failure
        class _SlowEDA(EDAService):
            def analyze(self, frame, **kwargs):
                time.sleep(0.85)
                return super().analyze(frame, **kwargs)

        partial_res = run_parallel_analysis_subgraph(
            session_id="bench25_partial",
            dataset_id="ds_rel",
            file_path=str(csv_path),
            file_type="csv",
            max_retries=1,
            toolkit=ParallelAnalysisToolkit(
                profiler=DataProfiler(),
                eda_service=_SlowEDA(),
                anomaly_detector=AnomalyDetector(),
                insight_agent=_offline_insight_agent(),
                worker_timeout_seconds=0.6,
            ),
        )

        class _BrokenProfiler(DataProfiler):
            def profile(self, frame, **kwargs):
                raise ValueError("corrupt_schema")

        class _BrokenEDA(EDAService):
            def analyze(self, frame, **kwargs):
                raise ValueError("missing_numeric")

        class _BrokenAnomaly(AnomalyDetector):
            def detect(self, frame, **kwargs):
                raise RuntimeError("iso_crash")

        total_fail_res = run_parallel_analysis_subgraph(
            session_id="bench25_total_fail",
            dataset_id="ds_rel",
            file_path=str(csv_path),
            file_type="csv",
            max_retries=0,
            toolkit=ParallelAnalysisToolkit(
                profiler=_BrokenProfiler(),
                eda_service=_BrokenEDA(),
                anomaly_detector=_BrokenAnomaly(),
                insight_agent=_offline_insight_agent(),
                worker_timeout_seconds=5.0,
            ),
        )

        # 5. Direct HITL in-node backend guard check
        runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(), checkpointer=MemorySaver()
        )
        hitl_guard_blocked = False
        try:
            runner._node_execute_approved_action(
                {
                    "session_id": "s1",
                    "dataset_id": "ds_rel",
                    "approval_decision": "rejected",
                    "risk_category": "drop_data",
                }
            )
        except PermissionError:
            hitl_guard_blocked = True

    report = {
        "timeout_recovery": {
            "recovered_value": t_res,
            "attempts": len(t_events) + 1,
            "first_attempt_category": (
                t_events[0]["error_category"] if t_events else None
            ),
            "error_none": t_err is None,
            "passed": t_res == "recovered_ok" and len(t_events) == 1 and t_err is None,
        },
        "non_retryable_fail_fast": non_retry_results,
        "unified_worker_envelopes": {
            "planner_status": plan_env.status,
            "visualization_status": viz_env.status,
            "ml_status": ml_env.status,
            "report_status": rep_env.status,
            "invalid_ml_status": bad_ml_env.status,
            "invalid_ml_category": bad_ml_env.error_category,
            "all_valid": (
                plan_env.status == "ok"
                and viz_env.status == "ok"
                and ml_env.status == "ok"
                and rep_env.status == "ok"
                and bad_ml_env.status == "failed"
                and bad_ml_env.error_category == "validation"
            ),
        },
        "partial_failure_aggregation": {
            "mixed_status": partial_res["status"],
            "mixed_coordination_status": partial_res["coordination_status"],
            "mixed_unavailable": partial_res["final_report"]["unavailable_analyses"],
            "mixed_eda_error_category": (
                partial_res["node_errors"][0].get("error_category")
                if partial_res.get("node_errors")
                else None
            ),
            "total_fail_status": total_fail_res["status"],
            "passed": (
                partial_res["status"] == "partial"
                and "eda" in partial_res["final_report"]["unavailable_analyses"]
                and partial_res["data"]["profile"] is not None
                and partial_res["data"]["anomalies"] is not None
                and total_fail_res["status"] == "failed"
            ),
        },
        "backend_hitl_in_node_guard_blocked": hitl_guard_blocked,
        "all_checks_passed": (
            t_res == "recovered_ok"
            and all(v["fail_fast_ok"] for v in non_retry_results.values())
            and plan_env.status == "ok"
            and viz_env.status == "ok"
            and ml_env.status == "ok"
            and rep_env.status == "ok"
            and bad_ml_env.status == "failed"
            and partial_res["status"] == "partial"
            and total_fail_res["status"] == "failed"
            and hitl_guard_blocked
        ),
    }

    SCRATCH_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    if not summary["all_checks_passed"]:
        sys.exit(1)
