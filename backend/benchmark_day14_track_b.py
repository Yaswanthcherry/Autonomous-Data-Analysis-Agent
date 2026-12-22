"""
Day 14 (Track B: Multi-Agent Communication & Coordination) Benchmark Script.

Executes and records results for:
  1. Contract validation (valid envelopes + rejected violations)
  2. Conflict detection & confidence downgrade (including dataset_version drift)
  3. Partial-failure coordination (degraded_partial preserving healthy branches)
  4. End-to-end run on sample dataset with dataset_id + HITL resume parity

Saves results to `<repo_root>/scratch/benchmark_day14_track_b_results.json`.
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

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.insight_agent import InsightAgent  # noqa: E402
from app.memory.analysis_memory import AnalysisMemory  # noqa: E402
from app.orchestration.conflict_resolver import resolve_conflicts  # noqa: E402
from app.orchestration.contracts import (  # noqa: E402
    CoordinationLedger,
    build_agent_envelope,
)
from app.orchestration.subgraphs import ParallelAnalysisToolkit  # noqa: E402
from app.orchestration.workflow import (  # noqa: E402
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from services.anomaly_detector import AnomalyDetector  # noqa: E402
from services.data_profiler import DataProfiler  # noqa: E402
from services.eda_service import EDAService  # noqa: E402


def _create_sample_dataset(tmp_dir: Path) -> Path:
    np.random.seed(14)
    n = 36
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [24.0 + (i % 14) for i in range(n - 2)] + [None, 135.0],
            "Fare": [12.0 + i * 3.0 for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    csv_path = tmp_dir / "sample_titanic_day14.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def run_benchmark() -> dict:
    started = time.time()
    results: dict = {"day": 14, "track": "B", "scenarios": {}}

    # ── 1. Contract validation ────────────────────────────────────────────────
    ledger = CoordinationLedger(
        expected_dataset_id="ds-bench",
        expected_session_id="sess-bench",
        expected_correlation_id="corr-bench",
    )
    valid = build_agent_envelope(
        agent_name="ProfilerAgent",
        task_id="bench-prof",
        status="ok",
        result={"rows": 36, "cols": 5},
        evidence=[
            {"dataset_id": "ds-bench", "session_id": "sess-bench", "dataset_version": 0}
        ],
        confidence=0.98,
        correlation_id="corr-bench",
    )
    v_ok, _ = ledger.record(valid)
    bad_missing_ok, _ = ledger.record({"agent_name": "ProfilerAgent"})
    bad_conf_ok, _ = ledger.record({**valid.model_dump(), "confidence": 1.8})
    bad_df_ok, _ = ledger.record(
        {**valid.model_dump(), "evidence": [pd.DataFrame({"x": [1]})]}
    )

    results["scenarios"]["1_contract_validation"] = {
        "passed": bool(
            v_ok and not bad_missing_ok and not bad_conf_ok and not bad_df_ok
        ),
        "valid_messages_recorded": len(ledger.messages),
        "violations_quarantined": len(ledger.contract_violations),
        "violation_types": [v["violation_type"] for v in ledger.contract_violations],
    }

    # ── 2. Conflict detection & confidence downgrade ──────────────────────────
    prof_env = build_agent_envelope(
        agent_name="ProfilerAgent",
        task_id="c-prof",
        status="ok",
        result={"rows": 36, "cols": 5, "total_nulls": 1, "duplicate_rows": 0},
        evidence=[{"dataset_id": "ds-bench", "dataset_version": 1}],
        confidence=1.0,
        correlation_id="corr-conflict",
    )
    eda_env = build_agent_envelope(
        agent_name="EDAAgent",
        task_id="c-eda",
        status="ok",
        result={"task_type": "classification", "target_candidate": "Survived"},
        evidence=[{"dataset_id": "ds-bench", "dataset_version": 1}],
        confidence=1.0,
        correlation_id="corr-conflict",
    )
    stale_qual_env = build_agent_envelope(
        agent_name="AnomalyDetector",
        task_id="c-qual",
        status="ok",
        result={"rows": 34, "total_nulls": 0, "duplicate_rows": 2},
        evidence=[{"dataset_id": "ds-bench", "dataset_version": 0}],
        confidence=0.95,
        correlation_id="corr-conflict",
    )
    bad_insight_env = build_agent_envelope(
        agent_name="InsightAgent",
        task_id="c-ins",
        status="ok",
        result={
            "findings": "Regression problem with zero nulls.",
            "claims": {
                "task_type": "regression",
                "target_candidate": "Fare",
                "rows": 120,
            },
        },
        evidence=[{"dataset_id": "ds-bench", "dataset_version": 1}],
        confidence=0.90,
        correlation_id="corr-conflict",
    )
    conflict_report = resolve_conflicts(
        [prof_env, eda_env, stale_qual_env, bad_insight_env],
        active_dataset_id="ds-bench",
        active_dataset_version=1,
    )
    results["scenarios"]["2_conflict_detection_resolution"] = {
        "passed": (
            conflict_report.coordination_status == "conflict_flagged"
            and len(conflict_report.conflicts_detected) >= 4
            and conflict_report.adjusted_confidences["InsightAgent"] < 0.90
            and conflict_report.canonical_facts["task_type"] == "classification"
        ),
        "coordination_status": conflict_report.coordination_status,
        "conflicts_count": len(conflict_report.conflicts_detected),
        "conflict_types": [
            c["conflict_type"] for c in conflict_report.conflicts_detected
        ],
        "adjusted_confidences": conflict_report.adjusted_confidences,
    }

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = _create_sample_dataset(Path(tmp))

        # ── 3. Partial-failure coordination ───────────────────────────────────
        class BrokenEDA(EDAService):
            def analyze(self, df):
                raise ValueError("Injected non-numeric type error in EDA")

        degraded_runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(),
            checkpointer=MemorySaver(),
            toolkit=ParallelAnalysisToolkit(
                profiler=DataProfiler(),
                eda_service=BrokenEDA(),
                anomaly_detector=AnomalyDetector(),
                insight_agent=InsightAgent(),
            ),
        )
        degraded_res = run_workflow_turn(
            session_id="bench-degraded",
            question="Run comprehensive analysis",
            dataset_id="ds-bench",
            file_path=str(csv_path),
            file_type="csv",
            user_id="bench-user",
            max_retries=1,
            runner=degraded_runner,
        )
        results["scenarios"]["3_partial_failure_coordination"] = {
            "passed": (
                degraded_res["status"] == "partial"
                and degraded_res["coordination_status"] == "degraded_partial"
                and degraded_res["data"]["profile"] is not None
                and degraded_res["data"]["anomalies"] is not None
                and degraded_res["data"]["insights"] is not None
                and degraded_res["data"]["eda"] is None
            ),
            "status": degraded_res["status"],
            "coordination_status": degraded_res["coordination_status"],
            "available_analyses": degraded_res["final_report"]["available_analyses"],
            "unavailable_analyses": degraded_res["final_report"][
                "unavailable_analyses"
            ],
            "agent_envelope_statuses": {
                m["agent_name"]: m["status"] for m in degraded_res["agent_messages"]
            },
        }

        # ── 4. End-to-end run + HITL parity ───────────────────────────────────
        e2e_runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(),
            checkpointer=MemorySaver(),
        )
        e2e_parallel = run_workflow_turn(
            session_id="bench-e2e",
            question="Run comprehensive analysis",
            dataset_id="ds-bench",
            file_path=str(csv_path),
            file_type="csv",
            user_id="bench-user",
            runner=e2e_runner,
        )
        hitl_pause = run_workflow_turn(
            session_id="bench-e2e",
            question="Drop column Age from dataset",
            user_id="bench-user",
            runner=e2e_runner,
        )
        hitl_resume = resume_workflow_turn(
            thread_id=hitl_pause["thread_id"],
            decision="approved",
            user_id="bench-user",
            runner=e2e_runner,
        )
        results["scenarios"]["4_e2e_and_hitl_parity"] = {
            "passed": (
                e2e_parallel["coordination_status"] == "complete"
                and len(e2e_parallel["agent_messages"]) == 4
                and hitl_pause["status"] == "pending_approval"
                and hitl_resume["status"] == "completed"
                and hitl_resume["dataset_version"] == 1
            ),
            "parallel_coordination_status": e2e_parallel["coordination_status"],
            "parallel_envelopes": len(e2e_parallel["agent_messages"]),
            "hitl_paused_status": hitl_pause["status"],
            "hitl_resumed_status": hitl_resume["status"],
            "new_dataset_version": hitl_resume["dataset_version"],
        }

    results["all_passed"] = all(s["passed"] for s in results["scenarios"].values())
    results["duration_ms"] = round((time.time() - started) * 1000.0, 2)

    out_path = REPO_ROOT / "scratch" / "benchmark_day14_track_b_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["all_passed"] else 1)
