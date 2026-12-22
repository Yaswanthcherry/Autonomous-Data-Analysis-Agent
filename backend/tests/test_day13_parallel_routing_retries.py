"""
Day 13 verification tests:
  (a) Conditional routing: direct vs parallel analysis vs HITL-gated vs safe fallback
  (b) Fan-out / fan-in parallel merging of profiling, EDA, and anomaly results
  (c) Reusable subgraph execution with checkpointing & strict session/thread isolation
  (d) Bounded retry & graceful error handling on transient and permanent node failures
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.memory.analysis_memory import AnalysisMemory
from app.orchestration.checkpointing import build_thread_config
from app.orchestration.retry_policy import (
    TransientNodeError,
    execute_with_bounded_retry,
)
from app.orchestration.subgraphs import (
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from services.anomaly_detector import AnomalyDetector
from services.data_profiler import DataProfiler
from services.eda_service import EDAService

# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def titanic_rich_csv(tmp_path: Path) -> Path:
    np.random.seed(42)
    n = 30
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [20.0 + (i % 15) for i in range(n - 1)]
            + [140.0],  # includes an outlier
            "Fare": [10.0 + i * 2.5 for i in range(n - 1)] + [900.0],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    p = tmp_path / "titanic_rich.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def sales_rich_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame(
        {
            "OrderId": list(range(1, 26)),
            "Region": ["North" if i % 2 == 0 else "South" for i in range(25)],
            "Revenue": [100.0 + i * 10.0 for i in range(25)],
        }
    )
    p = tmp_path / "sales_rich.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def isolated_runner() -> AnalysisWorkflowRunner:
    return AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
    )


# ── (a) Conditional Routing Across All 4 Paths ─────────────────────────────────


def test_conditional_routing_direct_vs_parallel_vs_hitl_vs_fallback(
    titanic_rich_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    # 1. Safe fallback / abstain when no dataset is bound to session
    r_abstain = run_workflow_turn(
        session_id="sess-empty",
        question="What is the survival rate?",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r_abstain["status"] == "abstained"
    assert r_abstain["workflow_mode"] == "safe_fallback"
    assert r_abstain["data"]["reason"] == "missing_dataset_context"

    # 2. Direct analytical / follow-up path
    r_direct = run_workflow_turn(
        session_id="sess-routing",
        question="What is the survival rate?",
        dataset_id="ds-titanic",
        file_path=str(titanic_rich_csv),
        file_type="csv",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r_direct["status"] == "completed"
    assert r_direct["workflow_mode"] == "direct_analysis"
    assert "50.00%" in r_direct["answer"]

    # 3. Parallel multi-agent analysis path (resolves active dataset from memory!)
    r_parallel = run_workflow_turn(
        session_id="sess-routing",
        question="Run comprehensive analysis and data quality check",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r_parallel["status"] == "completed"
    assert r_parallel["workflow_mode"] == "parallel_analysis"
    assert set(r_parallel["completed_branches"]) == {
        "profiling",
        "eda",
        "anomaly_detection",
    }

    # 4. HITL gated path (still protected on same thread_id)
    r_hitl = run_workflow_turn(
        session_id="sess-routing",
        question="Drop column Fare from dataset",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r_hitl["status"] == "pending_approval"
    assert r_hitl["workflow_mode"] == "hitl_gated"
    assert r_hitl["proposed_action"]["action_type"] == "drop_columns"

    # Resuming HITL approval works cleanly after parallel turns on same thread_id
    r_resumed = resume_workflow_turn(
        thread_id=r_hitl["thread_id"],
        decision="approved",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r_resumed["status"] == "completed"
    assert r_resumed["dataset_version"] == 1


# ── (b) Fan-Out / Fan-In Merge-Safe State Updates ──────────────────────────────


def test_fan_out_fan_in_parallel_merges_without_state_conflicts(
    titanic_rich_csv: Path,
    isolated_runner: AnalysisWorkflowRunner,
):
    r1 = run_workflow_turn(
        session_id="sess-parallel",
        question="Perform full analysis and exploratory data analysis",
        dataset_id="ds-titanic",
        file_path=str(titanic_rich_csv),
        file_type="csv",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r1["status"] == "completed"
    assert set(r1["completed_branches"]) == {"profiling", "eda", "anomaly_detection"}
    assert r1["node_errors"] == []

    data = r1["data"]
    assert data["profile"]["shape"] == {"rows": 30, "cols": 5}
    assert data["eda"]["task_type"] == "classification"
    assert data["eda"]["target_candidate"] == "Survived"
    assert "Age" in data["anomalies"]["iqr"]
    assert data["anomalies"]["iqr"]["Age"]["count"] >= 1

    # Running a second parallel turn on the same thread_id must NOT duplicate branch names
    r2 = run_workflow_turn(
        session_id="sess-parallel",
        question="Run data quality audit",
        user_id="u-1",
        runner=isolated_runner,
    )
    assert r2["status"] == "completed"
    assert sorted(r2["completed_branches"]) == ["anomaly_detection", "eda", "profiling"]


# ── (c) Standalone Subgraph Execution & Checkpointer Session Isolation ─────────


def test_reusable_subgraph_with_checkpointing_and_session_isolation(
    titanic_rich_csv: Path,
    sales_rich_csv: Path,
):
    cp = MemorySaver()

    res_a = run_parallel_analysis_subgraph(
        session_id="sub-sess-a",
        dataset_id="ds-titanic",
        file_path=str(titanic_rich_csv),
        user_id="user-1",
        checkpointer=cp,
    )
    res_b = run_parallel_analysis_subgraph(
        session_id="sub-sess-b",
        dataset_id="ds-sales",
        file_path=str(sales_rich_csv),
        user_id="user-2",
        checkpointer=cp,
    )

    assert res_a["thread_id"] != res_b["thread_id"]
    assert res_a["status"] == "completed"
    assert res_b["status"] == "completed"
    assert res_a["data"]["eda"]["target_candidate"] == "Survived"
    assert res_b["data"]["eda"]["target_candidate"] == "Revenue"
    assert res_a["data"]["profile"]["shape"]["rows"] == 30
    assert res_b["data"]["profile"]["shape"]["rows"] == 25

    # Verify checkpointer stored separate snapshots per thread_id
    from app.orchestration.subgraphs import build_parallel_analysis_subgraph

    sg = build_parallel_analysis_subgraph(checkpointer=cp)
    snap_a = sg.get_state(
        build_thread_config(session_id="sub-sess-a", user_id="user-1")
    )
    snap_b = sg.get_state(
        build_thread_config(session_id="sub-sess-b", user_id="user-2")
    )
    assert snap_a.values["dataset_id"] == "ds-titanic"
    assert snap_b.values["dataset_id"] == "ds-sales"


# ── (d) Bounded Retry & Graceful Error Recovery ────────────────────────────────


def test_bounded_retry_unit_recovery_and_exhaustion():
    attempts = {"count": 0}

    def _flaky_twice():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientNodeError(f"temporary blip #{attempts['count']}")
        return {"ok": True}

    val, retries, err = execute_with_bounded_retry(
        "flaky_step",
        _flaky_twice,
        max_retries=2,
        base_delay_seconds=0.0,
    )
    assert val == {"ok": True}
    assert err is None
    assert attempts["count"] == 3
    assert len(retries) == 2
    assert all(r["will_retry"] is True for r in retries)

    # Permanent exhaustion stops strictly at 1 + max_retries attempts (never loops infinitely)
    fail_attempts = {"count": 0}

    def _always_fails():
        fail_attempts["count"] += 1
        raise TransientNodeError("persistent outage")

    val2, retries2, err2 = execute_with_bounded_retry(
        "dead_step",
        _always_fails,
        max_retries=2,
        base_delay_seconds=0.0,
    )
    assert val2 is None
    assert fail_attempts["count"] == 3
    assert len(retries2) == 3
    assert retries2[-1]["will_retry"] is False
    assert err2 is not None
    assert err2["attempts"] == 3
    assert err2["recoverable"] is True


def test_parallel_subgraph_recovers_from_transient_failure_and_degrades_gracefully_on_fatal_branch(
    titanic_rich_csv: Path,
):
    class FlakyProfiler(DataProfiler):
        def __init__(self):
            self.calls = 0

        def profile(self, df):
            self.calls += 1
            if self.calls == 1:
                raise TransientNodeError("transient profiler glitch")
            return super().profile(df)

    class AlwaysFailingEDA(EDAService):
        def __init__(self):
            self.calls = 0

        def analyze(self, df):
            self.calls += 1
            raise TransientNodeError("EDA service unavailable")

    flaky_profiler = FlakyProfiler()
    failing_eda = AlwaysFailingEDA()
    toolkit = ParallelAnalysisToolkit(
        profiler=flaky_profiler,
        eda_service=failing_eda,
        anomaly_detector=AnomalyDetector(),
    )

    runner = AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
        toolkit=toolkit,
    )

    res = run_workflow_turn(
        session_id="sess-retry-partial",
        question="Run comprehensive analysis",
        dataset_id="ds-titanic",
        file_path=str(titanic_rich_csv),
        file_type="csv",
        user_id="u-retry",
        max_retries=2,
        runner=runner,
    )

    # Profiler recovered after 1 retry; Anomaly succeeded;
    # EDA exhausted bounded retries (3 attempts)
    assert flaky_profiler.calls == 2
    assert failing_eda.calls == 3
    assert res["status"] == "partial"
    assert res["data"]["profile"] is not None
    assert res["data"]["anomalies"] is not None
    assert res["data"]["eda"] is None
    assert len(res["node_errors"]) == 1
    assert res["node_errors"][0]["node"] == "eda"
    assert res["node_errors"][0]["attempts"] == 3
    assert "EDA service unavailable" in res["answer"]
