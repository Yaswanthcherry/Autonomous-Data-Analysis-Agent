"""
Day 16 (Track B) verification tests:
  1. Clean structured output validation across raw JSON, Markdown fences, and mixed prose
     with `dataset_id` and `dataset_version` (`int` <-> `"vN"`) normalization
  2. Malformed JSON & missing-field repair retries (`repair_attempts >= 1`, `repaired_json`)
  3. Exhausted-retry & offline LLM deterministic fallback (`deterministic_fallback` &
     `short_circuit_degraded`) without crashing or inventing unverified metrics
  4. Partial-failure (`degraded_partial`) & conflict (`conflict_flagged`) preservation
     across InsightAgent, ReportAgent, and LangGraph parallel workflow
  5. Cross-dataset leakage, version mismatch, `extra="forbid"`, and DataFrame/Series rejection
  6. Regression parity with HITL approval gates & versioned datasets
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from agents.insight_agent import InsightAgent
from agents.report_agent import ReportAgent
from agents.schemas import InsightInput
from app.memory.analysis_memory import AnalysisMemory
from app.orchestration.structured_output import parse_and_validate_analytics_output
from app.orchestration.subgraphs import (
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from app.schemas.analytics_output import (
    GroundedMetric,
    StructuredAnalyticsResponse,
    normalize_dataset_version,
)


@pytest.fixture
def sample_titanic_csv(tmp_path: Path) -> Path:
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
    csv_path = tmp_path / "titanic_day16.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _sample_branch_outputs() -> tuple[dict, dict, dict]:
    profile = {
        "shape": {"rows": 36, "cols": 5},
        "rows": 36,
        "cols": 5,
        "duplicate_rows": 0,
        "memory_mb": 0.02,
    }
    eda = {
        "task_type": "classification",
        "target_candidate": "Survived",
        "skewed_columns": [{"column": "Age", "skewness": 2.4}],
        "high_cardinality_columns": [],
    }
    anomalies = {
        "iqr": {"Age": {"count": 1}},
        "isolation_forest": {"count": 2},
    }
    return profile, eda, anomalies


def test_clean_structured_output_and_version_normalization():
    profile, eda, anomalies = _sample_branch_outputs()
    assert normalize_dataset_version(0) == "v0"
    assert normalize_dataset_version("1") == "v1"
    assert normalize_dataset_version("V2") == "v2"

    payload = {
        "dataset_id": "ds-titanic",
        "dataset_version": 1,
        "coordination_status": "complete",
        "summary": "Dataset ds-titanic v1 has 36 rows and classification target Survived.",
        "grounded_metrics": [
            {"metric_name": "row_count", "value": 36, "source_agent": "profiler"},
            {
                "metric_name": "target_candidate",
                "value": "Survived",
                "source_agent": "eda",
                "column": "Survived",
            },
        ],
        "key_findings": ["36 rows profiled; binary target Survived identified."],
        "risk_warnings": [],
        "unavailable_analyses": [],
        "conflicts": [],
        "confidence": 0.91,
        "requires_human_approval": False,
        "parse_mode": "llm_structured",
        "repair_attempts": 0,
    }

    # Test mixed prose + fenced JSON extraction with string "v1" active turn version
    raw_fenced = f"Here is the verified summary:\n```json\n{json.dumps(payload)}\n```"
    resp, errs = parse_and_validate_analytics_output(
        raw_fenced,
        dataset_id="ds-titanic",
        dataset_version="v1",
        profile_result=profile,
        eda_result=eda,
        anomaly_result=anomalies,
    )
    assert errs == []
    assert isinstance(resp, StructuredAnalyticsResponse)
    assert resp.dataset_id == "ds-titanic"
    assert resp.dataset_version == "v1"
    assert resp.parse_mode == "llm_structured"
    assert resp.repair_attempts == 0
    assert resp.confidence == 0.91
    assert len(resp.grounded_metrics) == 2


def test_malformed_json_and_missing_fields_repair_retry():
    profile, eda, anomalies = _sample_branch_outputs()
    captured_errors: list[list[dict]] = []

    def repair_fn(broken_text, validation_errors, attempt):
        captured_errors.append(validation_errors)
        if attempt == 1:
            # First repair still misses required `summary` & has out-of-range confidence
            return json.dumps(
                {
                    "dataset_id": "ds-titanic",
                    "dataset_version": "v0",
                    "coordination_status": "complete",
                    "confidence": 1.8,
                    "requires_human_approval": False,
                }
            )
        # Second repair returns full compliant schema
        return json.dumps(
            {
                "dataset_id": "ds-titanic",
                "dataset_version": "v0",
                "coordination_status": "complete",
                "summary": "Repaired summary after Pydantic validation feedback.",
                "grounded_metrics": [
                    {
                        "metric_name": "row_count",
                        "value": 36,
                        "source_agent": "profiler",
                    }
                ],
                "key_findings": ["36 rows verified cleanly."],
                "risk_warnings": [],
                "unavailable_analyses": [],
                "conflicts": [],
                "confidence": 0.84,
                "requires_human_approval": False,
            }
        )

    resp, errs = parse_and_validate_analytics_output(
        "{not valid json at all!!!",
        dataset_id="ds-titanic",
        dataset_version=0,
        profile_result=profile,
        eda_result=eda,
        anomaly_result=anomalies,
        llm_repair_fn=repair_fn,
        max_retries=2,
    )

    assert len(captured_errors) == 2
    assert captured_errors[0][0]["error_type"] == "json_parse_error"
    assert any(
        e["error_type"] == "pydantic_validation_error" for e in captured_errors[1]
    )
    assert resp.parse_mode == "repaired_json"
    assert resp.repair_attempts == 2
    assert resp.dataset_version == "v0"
    assert len(errs) >= 2


def test_exhausted_retries_and_offline_deterministic_fallback():
    profile, eda, anomalies = _sample_branch_outputs()
    calls = 0

    def always_broken(prompt_or_text):
        nonlocal calls
        calls += 1
        return "still broken non-json response"

    resp, errs = parse_and_validate_analytics_output(
        '{"dataset_id": "ds-titanic", "summary": "missing required fields"}',
        dataset_id="ds-titanic",
        dataset_version=1,
        profile_result=profile,
        eda_result=eda,
        anomaly_result=anomalies,
        llm_repair_fn=always_broken,
        max_retries=5,  # Should cap strictly at 2 retries
    )

    assert calls == 2
    assert resp.parse_mode == "deterministic_fallback"
    assert resp.repair_attempts == 2
    assert resp.dataset_id == "ds-titanic"
    assert resp.dataset_version == "v1"
    metric_names = {m.metric_name for m in resp.grounded_metrics}
    assert "row_count" in metric_names
    assert "target_candidate" in metric_names
    assert "isolation_forest_anomalies" in metric_names
    assert len(errs) >= 3

    # Short-circuit degraded when zero core branches succeeded and LLM is offline
    short_resp, _ = parse_and_validate_analytics_output(
        None,
        dataset_id="ds-titanic",
        dataset_version="v0",
        coordination_status="degraded_partial",
        unavailable_analyses=["profiling", "eda", "anomaly_detection"],
    )
    assert short_resp.parse_mode == "short_circuit_degraded"
    assert short_resp.coordination_status == "degraded_partial"
    assert short_resp.confidence == 0.25


def test_cross_dataset_leakage_extra_forbid_and_dataframe_rejection():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    # Direct DataFrame/Series rejection on Pydantic schemas
    with pytest.raises(ValidationError, match="DataFrame"):
        GroundedMetric(
            metric_name="leak",
            value=df,  # type: ignore[arg-type]
            source_agent="profiler",
        )

    with pytest.raises(ValidationError, match="DataFrame"):
        StructuredAnalyticsResponse(
            dataset_id="ds-1",
            coordination_status="complete",
            summary="bad",
            conflicts=[{"df": df}],
            confidence=0.8,
            requires_human_approval=False,
            parse_mode="llm_structured",
            repair_attempts=0,
        )

    # Extra fields rejected (extra="forbid")
    with pytest.raises(ValidationError):
        StructuredAnalyticsResponse(
            dataset_id="ds-1",
            coordination_status="complete",
            summary="ok",
            confidence=0.8,
            requires_human_approval=False,
            parse_mode="llm_structured",
            repair_attempts=0,
            unexpected_extra="nope",  # type: ignore[call-arg]
        )

    # Cross-dataset ID mismatch & stale version mismatch trigger fallback safely
    leaked_json = json.dumps(
        {
            "dataset_id": "ds-OTHER-USER",
            "dataset_version": "v0",
            "coordination_status": "complete",
            "summary": "Leaked analysis from another dataset.",
            "confidence": 0.99,
            "requires_human_approval": False,
        }
    )
    profile, eda, anomalies = _sample_branch_outputs()
    resp, errs = parse_and_validate_analytics_output(
        leaked_json,
        dataset_id="ds-active",
        dataset_version="v1",
        profile_result=profile,
        eda_result=eda,
        anomaly_result=anomalies,
    )
    assert resp.dataset_id == "ds-active"
    assert resp.dataset_version == "v1"
    assert resp.parse_mode == "deterministic_fallback"
    assert any(e["error_type"] == "dataset_id_mismatch" for e in errs)

    stale_ver_json = json.dumps(
        {
            "dataset_id": "ds-active",
            "dataset_version": "v0",
            "coordination_status": "complete",
            "summary": "Stale v0 output.",
            "confidence": 0.95,
            "requires_human_approval": False,
        }
    )
    resp_ver, errs_ver = parse_and_validate_analytics_output(
        stale_ver_json,
        dataset_id="ds-active",
        dataset_version=1,
        profile_result=profile,
    )
    assert resp_ver.dataset_version == "v1"
    assert resp_ver.parse_mode == "deterministic_fallback"
    assert any(e["error_type"] == "dataset_version_mismatch" for e in errs_ver)


def test_partial_failure_conflicts_agents_and_hitl_parity(sample_titanic_csv: Path):
    # 1. Partial-failure subgraph: EDA fails, profiling & anomaly remain intact
    class BrokenEDA:
        def analyze(self, df):
            raise ValueError("Unsupported non-numeric correlation dtype")

    toolkit = ParallelAnalysisToolkit(eda_service=BrokenEDA())
    res = run_parallel_analysis_subgraph(
        session_id="sess-day16-partial",
        dataset_id="ds-titanic",
        file_path=str(sample_titanic_csv),
        dataset_version=1,
        toolkit=toolkit,
        checkpointer=MemorySaver(),
    )
    assert res["status"] == "partial"
    assert res["coordination_status"] == "degraded_partial"
    so = res["structured_output"]
    assert so is not None
    assert so["coordination_status"] == "degraded_partial"
    assert "eda" in so["unavailable_analyses"]
    assert so["parse_mode"] == "deterministic_fallback"
    assert any(m["source_agent"] == "profiler" for m in so["grounded_metrics"])
    assert any(m["source_agent"] == "anomaly" for m in so["grounded_metrics"])

    # 2. Agent integration: InsightAgent & ReportAgent produce validated StructuredAnalyticsResponse
    profile, eda, anomalies = _sample_branch_outputs()
    insight_agent = InsightAgent()
    env = insight_agent.synthesize_with_envelope(
        profile=profile,
        cleaning={"actions": []},
        anomalies=anomalies,
        eda=eda,
        model_results=[],
        input_=InsightInput(
            job_id="j16", task_type="classification", target_column="Survived"
        ),
        dataset_id="ds-titanic",
        dataset_version="v1",
        conflicts=[{"conflict_type": "mock_conflict", "severity": "medium"}],
        coordination_status="conflict_flagged",
    )
    assert env.status == "ok"
    assert env.result["structured_output"]["coordination_status"] == "conflict_flagged"
    assert env.result["structured_output"]["confidence"] <= 0.75

    report_agent = ReportAgent()
    rep_struct, rep_errs = report_agent.build_structured_report(
        dataset_id="ds-titanic",
        dataset_version=1,
        profile=profile,
        eda=eda,
        anomalies=anomalies,
        requires_human_approval=True,
    )
    assert rep_errs == []
    assert rep_struct.requires_human_approval is True
    assert rep_struct.dataset_version == "v1"

    # 3. End-to-end LangGraph turn + HITL approval/resume parity
    runner = AnalysisWorkflowRunner(memory=AnalysisMemory(), checkpointer=MemorySaver())
    turn_par = run_workflow_turn(
        session_id="sess-day16-e2e",
        question="Run comprehensive analysis on this dataset",
        dataset_id="ds-titanic",
        file_path=str(sample_titanic_csv),
        file_type="csv",
        user_id="user-16",
        runner=runner,
    )
    assert turn_par["status"] == "completed"
    assert turn_par["structured_output"] is not None
    assert turn_par["structured_output"]["dataset_id"] == "ds-titanic"

    turn_hitl = run_workflow_turn(
        session_id="sess-day16-e2e",
        question="Drop rows with missing Age",
        dataset_id="ds-titanic",
        file_path=str(sample_titanic_csv),
        file_type="csv",
        user_id="user-16",
        runner=runner,
    )
    assert turn_hitl["status"] == "pending_approval"
    resumed = resume_workflow_turn(
        thread_id=turn_hitl["thread_id"],
        decision="approved",
        user_id="user-16",
        runner=runner,
    )
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1
