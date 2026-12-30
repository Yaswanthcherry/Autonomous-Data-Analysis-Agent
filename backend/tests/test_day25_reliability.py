"""
Day 25 (Track B: Advanced Agent Reliability) Automated Verification Tests.

Covers:
  1. Per-worker `timeout_seconds` enforcement, `WorkerTimeoutError` retries & recovery/exhaustion
  2. Explicit `NON_RETRYABLE_EXCEPTIONS` fail-fast (`PermissionError`, `FileNotFoundError`,
     `ValueError`, `SecurityViolationError`) — never retried via `OSError` inheritance
  3. Unified `run_with_envelope` contracts (`PlannerAgent`, `MLAgent`, `VisualizationAgent`,
     `ReportAgent`) with argument validation & `error_category` reporting
  4. Mixed 3-of-4 partial failure (`status="partial"`) vs total core failure (`status="failed"`)
     and sequential AI fallback marking `status="partial"` when `ai_err` occurs
  5. Backend in-node HITL enforcement (`approval_decision == "approved"`) & job endpoint
     cross-user ownership (`403 Forbidden`)
  6. Day 25 benchmark run saving `scratch/benchmark_day25_reliability.json`
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from agents.ml_agent import MLAgent
from agents.planner_agent import PlannerAgent
from agents.report_agent import ReportAgent
from agents.schemas import MLInput, PlannerInput, ReportInput, VisualizationInput
from agents.visualization_agent import VisualizationAgent
from app.memory.analysis_memory import AnalysisMemory
from app.orchestration.checkpointing import MemorySaver
from app.orchestration.contracts import AgentMessageEnvelope
from app.orchestration.retry_policy import (
    NonRetryableNodeError,
    SecurityViolationError,
    TransientNodeError,
    WorkerTimeoutError,
    execute_with_bounded_retry,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from benchmark_day25_reliability import SCRATCH_OUTPUT_PATH, run_benchmark
from core.config import settings
from tests.conftest import TestSessionLocal
from models.analysis import AnalysisJob
from models.dataset import Dataset
from models.user import User


def test_worker_timeout_recovery_and_exhaustion():
    attempts = {"count": 0}

    def _always_hang():
        attempts["count"] += 1
        time.sleep(0.25)
        return "never"

    val, events, err = execute_with_bounded_retry(
        "stalled_worker",
        _always_hang,
        max_retries=1,
        base_delay_seconds=0.005,
        timeout_seconds=0.04,
    )
    assert val is None
    assert attempts["count"] == 2
    assert len(events) == 2
    assert all(e["error_category"] == "timeout" for e in events)
    assert err is not None
    assert err["error_type"] == WorkerTimeoutError.__name__
    assert err["error_category"] == "timeout"
    assert err["recoverable"] is True


@pytest.mark.parametrize(
    ("exc_factory", "expected_cat"),
    [
        (lambda: PermissionError("acl_denied"), "auth_scope"),
        (lambda: FileNotFoundError("missing_file.csv"), "validation"),
        (lambda: ValueError("bad_column_arg"), "validation"),
        (lambda: KeyError("missing_key"), "validation"),
        (lambda: TypeError("wrong_type"), "validation"),
        (lambda: NonRetryableNodeError("terminal_policy"), "validation"),
        (lambda: SecurityViolationError("blocked_injection"), "security_blocked"),
    ],
)
def test_non_retryable_exceptions_fail_fast_even_under_oserror_hierarchy(
    exc_factory, expected_cat: str
):
    calls = {"n": 0}

    def _fail():
        calls["n"] += 1
        raise exc_factory()

    val, events, err = execute_with_bounded_retry(
        "strict_worker",
        _fail,
        max_retries=3,
        base_delay_seconds=0.01,
    )
    assert val is None
    assert calls["n"] == 1
    assert len(events) == 1
    assert events[0]["retryable"] is False
    assert events[0]["will_retry"] is False
    assert err is not None
    assert err["error_category"] == expected_cat
    assert err["recoverable"] is False


def test_transient_node_error_recovers_with_bounded_backoff():
    state = {"n": 0}

    def _recovering():
        state["n"] += 1
        if state["n"] < 2:
            raise TransientNodeError("temporary blip")
        return {"ok": True}

    val, events, err = execute_with_bounded_retry(
        "transient_worker",
        _recovering,
        max_retries=2,
        base_delay_seconds=0.005,
    )
    assert val == {"ok": True}
    assert err is None
    assert len(events) == 1
    assert events[0]["error_category"] == "transient_io"
    assert events[0]["will_retry"] is True


def test_unified_worker_envelopes_for_remaining_agents(tmp_path: Path):
    rng = np.random.default_rng(10)
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, size=50).astype(float),
            "fare": rng.normal(35.0, 8.0, size=50),
            "target": rng.choice([0, 1], size=50),
        }
    )
    csv_path = tmp_path / "ds_workers.csv"
    df.to_csv(csv_path, index=False)

    p_env = PlannerAgent().run_with_envelope(
        df,
        PlannerInput(file_path=str(csv_path), file_type="csv", job_id="j25"),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    v_env = VisualizationAgent().run_with_envelope(
        df,
        {"correlation_matrix": {}},
        VisualizationInput(
            job_id="j25", task_type="classification", target_column="target"
        ),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    m_env = MLAgent().run_with_envelope(
        df,
        MLInput(job_id="j25", task_type="classification", target_column="target"),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    r_env = ReportAgent().run_with_envelope(
        profile={"shape": {"rows": 50, "cols": 3}},
        cleaning={},
        eda={"task_type": "classification"},
        model_results=[],
        findings="Classification summary.",
        feature_recs="Keep age and fare.",
        insights="Balanced classes.",
        summary="Report ready.",
        input_=ReportInput(job_id="j25", output_dir=str(tmp_path / "reports")),
        dataset_id="ds_workers",
        dataset_version=2,
    )

    for env in (p_env, v_env, m_env, r_env):
        assert env.status == "ok"
        assert env.evidence[0]["dataset_id"] == "ds_workers"
        assert env.evidence[0]["dataset_version"] == 2
        AgentMessageEnvelope.model_validate(env.model_dump())

    # Invalid arguments yield clean failed envelopes with error_category="validation"
    empty_plan_env = PlannerAgent().run_with_envelope(
        pd.DataFrame(),
        PlannerInput(file_path=str(csv_path), file_type="csv", job_id="j25"),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    bad_viz_env = VisualizationAgent().run_with_envelope(
        df,
        None,  # type: ignore[arg-type]
        VisualizationInput(
            job_id="j25", task_type="classification", target_column="target"
        ),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    bad_report_env = ReportAgent().run_with_envelope(
        profile={},
        cleaning={},
        eda={},
        model_results=[],
        findings="",
        feature_recs="",
        insights="",
        summary="",
        input_=ReportInput(job_id="j25", output_dir=""),
        dataset_id="ds_workers",
        dataset_version=2,
    )
    for bad_env in (empty_plan_env, bad_viz_env, bad_report_env):
        assert bad_env.status == "failed"
        assert bad_env.error_category == "validation"


def test_sequential_ai_fallback_marks_partial_and_hitl_guard_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    csv_path = tmp_path / "ds_fallback.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_csv(csv_path, index=False)

    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test_key_offline_12345")
    from services.ai_service import AIService

    async def _broken_ai(*_args, **_kwargs):
        raise ConnectionError("llm_down")

    monkeypatch.setattr(AIService, "answer_question", _broken_ai)

    runner = AnalysisWorkflowRunner(memory=AnalysisMemory(), checkpointer=MemorySaver())
    # Generic narrative question bypasses fast dispatch and hits AI fallback -> must report partial
    res = run_workflow_turn(
        session_id="day25_ai_partial",
        question="Explain the business implications of this dataset",
        dataset_id="ds_fallback",
        file_path=str(csv_path),
        max_retries=1,
        runner=runner,
    )
    assert res["status"] == "partial"
    assert res["node_errors"]
    assert res["error"] is not None

    # Backend HITL guard blocks direct execution without approved decision
    with pytest.raises(PermissionError, match="Backend HITL enforcement"):
        runner._node_execute_approved_action(
            {
                "session_id": "day25_ai_partial",
                "dataset_id": "ds_fallback",
                "approval_decision": None,
                "risk_category": "drop_data",
            }
        )

    # Full interrupt -> approve still executes cleanly
    paused = run_workflow_turn(
        session_id="day25_hitl_ok",
        question="Drop column b from dataset",
        dataset_id="ds_fallback",
        file_path=str(csv_path),
        runner=runner,
    )
    assert paused["status"] == "pending_approval"
    resumed = resume_workflow_turn(
        thread_id=paused["thread_id"], decision="approved", runner=runner
    )
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1


@pytest.mark.asyncio
async def test_analysis_job_endpoints_enforce_dataset_owner(client):
    # Register & log in owner and second user
    r_a = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "day25_owner@example.com",
            "password": "StrongPassword123!",
            "full_name": "Owner",
        },
    )
    assert r_a.status_code in (200, 201)
    l_a = await client.post(
        "/api/v1/auth/login",
        json={"email": "day25_owner@example.com", "password": "StrongPassword123!"},
    )
    assert l_a.status_code == 200
    token_a = l_a.json()["access_token"]

    r_b = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "day25_other@example.com",
            "password": "StrongPassword123!",
            "full_name": "Other",
        },
    )
    assert r_b.status_code in (200, 201)
    l_b = await client.post(
        "/api/v1/auth/login",
        json={"email": "day25_other@example.com", "password": "StrongPassword123!"},
    )
    assert l_b.status_code == 200
    token_b = l_b.json()["access_token"]

    async with TestSessionLocal() as db:
        from sqlalchemy import select

        u_res = await db.execute(
            select(User).where(User.email == "day25_owner@example.com")
        )
        owner = u_res.scalar_one()
        ds = Dataset(
            id="ds-day25-own",
            owner_id=owner.id,
            filename="own.csv",
            original_name="own.csv",
            file_path="/tmp/own.csv",
            file_type="csv",
            file_size=100,
        )
        job = AnalysisJob(
            id="job-day25-own",
            dataset_id=ds.id,
            status="completed",
            progress=100,
        )
        db.add(ds)
        db.add(job)
        await db.commit()

    # Owner succeeds (200), non-owner gets 403 Forbidden across all job endpoints
    for ep in ("status", "results", "charts", "models"):
        ok_resp = await client.get(
            f"/api/v1/analysis/job-day25-own/{ep}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert ok_resp.status_code == 200

        deny_resp = await client.get(
            f"/api/v1/analysis/job-day25-own/{ep}",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert deny_resp.status_code == 403


def test_day25_benchmark_end_to_end():
    report = run_benchmark()
    assert SCRATCH_OUTPUT_PATH.exists()
    assert report["all_checks_passed"] is True
    assert report["timeout_recovery"]["passed"] is True
    assert report["unified_worker_envelopes"]["all_valid"] is True
    assert report["partial_failure_aggregation"]["passed"] is True
    assert report["backend_hitl_in_node_guard_blocked"] is True
