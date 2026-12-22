"""
Day 14 (Track B: Multi-Agent Communication & Coordination) tests:
  1. Strict Pydantic v2 `AgentMessageEnvelope` validation & `CoordinationLedger` violations
  2. Cross-agent conflict detection & deterministic resolution (including `dataset_version` drift)
  3. Partial-failure coordination (`degraded_partial` preserving healthy profiling/quality/insights)
  4. Agent `.run_with_envelope()` / `.synthesize_with_envelope()` & HITL resume parity
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langgraph.checkpoint.memory import MemorySaver

from agents.cleaner_agent import CleanerAgent
from agents.eda_agent import EDAAgent
from agents.insight_agent import InsightAgent
from agents.profiler_agent import ProfilerAgent
from agents.schemas import CleanerInput, EDAInput, InsightInput, ProfilerInput
from app.memory.analysis_memory import AnalysisMemory
from app.orchestration.conflict_resolver import resolve_conflicts
from app.orchestration.contracts import (
    CoordinationLedger,
    build_agent_envelope,
    validate_envelope,
)
from app.orchestration.subgraphs import ParallelAnalysisToolkit
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from services.anomaly_detector import AnomalyDetector
from services.data_profiler import DataProfiler
from services.eda_service import EDAService


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    np.random.seed(7)
    n = 30
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [22.0 + (i % 12) for i in range(n - 2)] + [None, 130.0],
            "Fare": [15.0 + i * 2.0 for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    p = tmp_path / "titanic_day14.csv"
    df.to_csv(p, index=False)
    return p


# ── 1. Contract Validation & CoordinationLedger ────────────────────────────────


def test_envelope_validation_and_contract_violations():
    valid_env = build_agent_envelope(
        agent_name="ProfilerAgent",
        task_id="t-1",
        status="success",  # alias normalized to "ok"
        result={"rows": 30, "cols": 5},
        evidence=[{"dataset_id": "ds-1", "session_id": "sess-1", "dataset_version": 0}],
        errors=[],
        confidence=0.95,
        correlation_id="corr-1",
    )
    assert valid_env.status == "ok"

    ledger = CoordinationLedger(
        expected_dataset_id="ds-1",
        expected_session_id="sess-1",
        expected_correlation_id="corr-1",
    )
    ok, viol = ledger.record(valid_env)
    assert ok is True
    assert viol is None

    # Missing required fields
    ok2, viol2 = ledger.record({"agent_name": "ProfilerAgent"})
    assert ok2 is False
    assert viol2["violation_type"] == "schema_validation_error"

    # Extra unknown field forbidden (extra="forbid")
    bad_extra = valid_env.model_dump()
    bad_extra["rogue_field"] = "unexpected"
    ok3, viol3 = ledger.record(bad_extra)
    assert ok3 is False
    assert viol3["violation_type"] == "schema_validation_error"

    # Out-of-range confidence
    bad_conf = valid_env.model_dump()
    bad_conf["confidence"] = 1.45
    ok4, viol4 = ledger.record(bad_conf)
    assert ok4 is False
    assert viol4["violation_type"] == "schema_validation_error"

    # DataFrame leakage blocked
    df_payload = valid_env.model_dump()
    df_payload["evidence"] = [pd.DataFrame({"a": [1, 2]})]
    ok5, viol5 = ledger.record(df_payload)
    assert ok5 is False
    assert viol5["violation_type"] == "dataframe_in_envelope"

    # dataset_id mismatch quarantined
    wrong_ds = valid_env.model_dump()
    wrong_ds["evidence"] = [{"dataset_id": "ds-other", "session_id": "sess-1"}]
    ok6, viol6 = ledger.record(wrong_ds)
    assert ok6 is False
    assert viol6["violation_type"] == "dataset_id_mismatch"

    # Only the 1 valid message was kept; 5 violations quarantined cleanly
    assert len(ledger.messages) == 1
    assert len(ledger.contract_violations) == 5


# ── 2. Cross-Agent Conflict Detection & Resolution ─────────────────────────────


def test_conflict_detection_and_confidence_downgrade():
    corr = "corr-conflict"
    prof_env = build_agent_envelope(
        agent_name="ProfilerAgent",
        task_id="prof-1",
        status="ok",
        result={"rows": 30, "cols": 5, "total_nulls": 1, "duplicate_rows": 0},
        evidence=[{"dataset_id": "ds-1", "dataset_version": 1}],
        confidence=1.0,
        correlation_id=corr,
    )
    qual_env = build_agent_envelope(
        agent_name="AnomalyDetector",
        task_id="qual-1",
        status="ok",
        result={"rows": 28, "total_nulls": 0, "duplicate_rows": 2},
        evidence=[
            {"dataset_id": "ds-1", "dataset_version": 0}
        ],  # stale v0 + mismatched counts
        confidence=0.95,
        correlation_id=corr,
    )
    eda_env = build_agent_envelope(
        agent_name="EDAAgent",
        task_id="eda-1",
        status="ok",
        result={"task_type": "classification", "target_candidate": "Survived"},
        evidence=[{"dataset_id": "ds-1", "dataset_version": 1}],
        confidence=1.0,
        correlation_id=corr,
    )
    insight_env = build_agent_envelope(
        agent_name="InsightAgent",
        task_id="ins-1",
        status="ok",
        result={
            "findings": "This is a regression dataset with no missing values.",
            "claims": {
                "task_type": "regression",
                "target_candidate": "Fare",
                "rows": 99,
            },
        },
        evidence=[{"dataset_id": "ds-1", "dataset_version": 1}],
        confidence=0.90,
        correlation_id=corr,
    )

    report = resolve_conflicts(
        [prof_env, qual_env, eda_env, insight_env],
        active_dataset_id="ds-1",
        active_dataset_version=1,
    )

    assert report.coordination_status == "conflict_flagged"
    conflict_types = {c["conflict_type"] for c in report.conflicts_detected}
    assert "dataset_version_drift" in conflict_types
    assert "profiling_vs_quality_row_count_mismatch" in conflict_types
    assert "statistics_vs_insights_task_type_mismatch" in conflict_types
    assert "statistics_vs_insights_target_mismatch" in conflict_types
    assert "profiling_vs_insights_row_count_mismatch" in conflict_types

    # Deterministic facts win
    assert report.canonical_facts["task_type"] == "classification"
    assert report.canonical_facts["target_candidate"] == "Survived"
    assert report.canonical_facts["rows"] == 30

    # Conflicting agents had confidence downgraded
    assert report.adjusted_confidences["InsightAgent"] < 0.90
    assert report.adjusted_confidences["AnomalyDetector"] < 0.95
    assert report.adjusted_confidences["ProfilerAgent"] == 1.0


def test_workflow_flags_conflicting_insight_agent_output(sample_csv: Path):
    class ConflictingInsightAgent(InsightAgent):
        def synthesize_with_envelope(self, *args, **kwargs):
            return build_agent_envelope(
                agent_name="InsightAgent",
                task_id=f"insights:{kwargs.get('session_id', 's')}",
                status="ok",
                result={
                    "findings": "Dataset has no missing values and is a regression problem.",
                    "claims": {
                        "task_type": "regression",
                        "target_candidate": "Fare",
                        "rows": 100,
                    },
                },
                evidence=[
                    {
                        "dataset_id": kwargs.get("dataset_id", ""),
                        "dataset_version": kwargs.get("dataset_version", 0),
                        "session_id": kwargs.get("session_id"),
                    }
                ],
                confidence=0.92,
                correlation_id=kwargs.get("correlation_id"),
            )

    runner = AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
        toolkit=ParallelAnalysisToolkit(insight_agent=ConflictingInsightAgent()),
    )
    res = run_workflow_turn(
        session_id="sess-conflict-e2e",
        question="Run comprehensive analysis",
        dataset_id="ds-titanic",
        file_path=str(sample_csv),
        file_type="csv",
        user_id="u-14",
        runner=runner,
    )
    assert res["coordination_status"] == "conflict_flagged"
    assert len(res["conflicts_detected"]) >= 2
    assert res["final_report"]["canonical_facts"]["task_type"] == "classification"
    assert res["final_report"]["adjusted_confidences"]["InsightAgent"] < 0.92


# ── 3. Partial-Failure Coordination ────────────────────────────────────────────


def test_partial_failure_degraded_partial_preserves_healthy_branches(sample_csv: Path):
    class FailingEDA(EDAService):
        def analyze(self, df):
            raise ValueError("Simulated invalid non-numeric dtype error in EDA")

    runner = AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
        toolkit=ParallelAnalysisToolkit(
            profiler=DataProfiler(),
            eda_service=FailingEDA(),
            anomaly_detector=AnomalyDetector(),
            insight_agent=InsightAgent(),
        ),
    )

    res = run_workflow_turn(
        session_id="sess-degraded",
        question="Run full analysis and data quality audit",
        dataset_id="ds-titanic",
        file_path=str(sample_csv),
        file_type="csv",
        user_id="u-14",
        max_retries=1,
        runner=runner,
    )

    assert res["status"] == "partial"
    assert res["coordination_status"] == "degraded_partial"
    assert res["data"]["profile"] is not None
    assert res["data"]["anomalies"] is not None
    assert res["data"]["insights"] is not None
    assert res["data"]["eda"] is None
    assert res["final_report"]["unavailable_analyses"] == ["eda"]
    assert "profiling" in res["final_report"]["available_analyses"]
    assert "anomaly_detection" in res["final_report"]["available_analyses"]
    assert "insights" in res["final_report"]["available_analyses"]
    assert "Unavailable analyses:" in res["answer"]

    # Every branch emitted a validated AgentMessageEnvelope
    assert len(res["agent_messages"]) == 4
    statuses = {m["agent_name"]: m["status"] for m in res["agent_messages"]}
    assert statuses["ProfilerAgent"] == "ok"
    assert statuses["AnomalyDetector"] == "ok"
    assert statuses["InsightAgent"] == "ok"
    assert statuses["EDAAgent"] == "failed"
    assert res["contract_violations"] == []


# ── 4. Agent Envelope Wrappers & End-to-End HITL Parity ────────────────────────


def test_agent_run_with_envelope_and_hitl_parity(sample_csv: Path):
    df = pd.read_csv(sample_csv)
    p_env = ProfilerAgent().run_with_envelope(
        df, ProfilerInput(job_id="j1"), dataset_id="ds-1"
    )
    e_env = EDAAgent().run_with_envelope(df, EDAInput(job_id="j1"), dataset_id="ds-1")
    _, c_env = CleanerAgent().run_with_envelope(
        df, CleanerInput(job_id="j1", original_shape=list(df.shape)), dataset_id="ds-1"
    )
    i_env = InsightAgent().synthesize_with_envelope(
        p_env.result,
        {},
        {},
        e_env.result,
        [],
        InsightInput(job_id="j1", task_type="classification", target_column="Survived"),
        dataset_id="ds-1",
    )

    for env in (p_env, e_env, c_env, i_env):
        validated, err = validate_envelope(env, expected_dataset_id="ds-1")
        assert validated is not None and err is None

    # End-to-end HITL gate still works after parallel coordination
    runner = AnalysisWorkflowRunner(memory=AnalysisMemory(), checkpointer=MemorySaver())
    r1 = run_workflow_turn(
        session_id="sess-e2e-hitl",
        question="Run comprehensive analysis",
        dataset_id="ds-1",
        file_path=str(sample_csv),
        file_type="csv",
        user_id="u-14",
        runner=runner,
    )
    assert r1["coordination_status"] == "complete"
    assert len(r1["agent_messages"]) == 4

    paused = run_workflow_turn(
        session_id="sess-e2e-hitl",
        question="Drop column Age from dataset",
        user_id="u-14",
        runner=runner,
    )
    assert paused["status"] == "pending_approval"

    resumed = resume_workflow_turn(
        thread_id=paused["thread_id"],
        decision="approved",
        user_id="u-14",
        runner=runner,
    )
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1
