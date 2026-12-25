"""
Day 19 (Track B) verification tests:
  1. Nested span emission (`request` + `profiler`, `eda`, `anomaly`,
     `insight_synthesis`, `output_validation`, `hitl_gate`) to JSONL
  2. P50 / P95 / P99 latency math, error rate, throughput, token/cost totals,
     tool success rates, and `parse_mode` breakdown
  3. Zero credential (`sk-...`, `gsk_...`, DSN, API keys) & zero DataFrame/Series leakage
  4. End-to-end `run_parallel_analysis_subgraph` + `run_workflow_turn` + HITL telemetry
  5. Read-only `GET /api/v1/observability/metrics` & `/traces?limit=20` HTTP 200
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langgraph.checkpoint.memory import MemorySaver

from api.v1.endpoints import observability as obs_ep
from app.memory.analysis_memory import AnalysisMemory
from app.observability.metrics import compute_llmops_metrics, percentile
from app.observability.tracer import AnalyticsRequestTracer, estimate_cost_usd
from app.orchestration.subgraphs import (
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    np.random.seed(19)
    n = 30
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [22.0 + (i % 14) for i in range(n - 1)] + [125.0],
            "Fare": [round(12.0 + i * 1.5, 2) for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    path = tmp_path / "day19_sample.csv"
    df.to_csv(path, index=False)
    return path


def test_percentile_and_metrics_aggregation():
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 99) == 42.0

    vals = [10.0, 20.0, 30.0, 40.0, 100.0]
    assert percentile(vals, 50) == 30.0
    assert percentile(vals, 95) == 88.0
    assert percentile(vals, 99) == 97.6

    events = [
        {
            "timestamp_ms": 1000.0,
            "request_id": "req-1",
            "trace_id": "tr-1",
            "span_id": "sp-1",
            "span_name": "request",
            "duration_ms": 50.0,
            "input_tokens": 100,
            "output_tokens": 40,
            "estimated_cost_usd": 0.001,
            "tool_status": "ok",
            "parse_mode": "llm_structured",
        },
        {
            "timestamp_ms": 1100.0,
            "request_id": "req-1",
            "trace_id": "tr-1",
            "span_id": "sp-2",
            "parent_span_id": "sp-1",
            "span_name": "profiler",
            "duration_ms": 12.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tool_status": "ok",
        },
        {
            "timestamp_ms": 1500.0,
            "request_id": "req-2",
            "trace_id": "tr-2",
            "span_id": "sp-3",
            "span_name": "request",
            "duration_ms": 150.0,
            "input_tokens": 200,
            "output_tokens": 80,
            "estimated_cost_usd": 0.002,
            "tool_status": "partial",
            "parse_mode": "repaired_json",
        },
        {
            "timestamp_ms": 1550.0,
            "request_id": "req-2",
            "trace_id": "tr-2",
            "span_id": "sp-4",
            "parent_span_id": "sp-3",
            "span_name": "eda",
            "duration_ms": 25.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tool_status": "failed",
            "error_type": "RuntimeError",
        },
        {
            "timestamp_ms": 2000.0,
            "request_id": "req-3",
            "trace_id": "tr-3",
            "span_id": "sp-5",
            "span_name": "request",
            "duration_ms": 80.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tool_status": "ok",
            "parse_mode": "deterministic_fallback",
        },
    ]

    summary = compute_llmops_metrics(events)
    assert summary["total_requests"] == 3
    assert summary["total_spans"] == 5
    assert summary["latency_ms"]["p50"] == 80.0
    assert summary["latency_ms"]["p95"] == 143.0
    assert summary["latency_ms"]["p99"] == 148.6
    assert summary["error_rate"] == pytest.approx(1 / 3, rel=1e-3)
    assert summary["throughput_rps"] == 3.0
    assert summary["tokens"]["input_tokens"] == 300
    assert summary["tokens"]["output_tokens"] == 120
    assert summary["tokens"]["total_tokens"] == 420
    assert summary["cost"]["total_estimated_cost_usd"] == pytest.approx(0.003)
    assert summary["tool_success_rates"]["profiler"]["success_rate"] == 1.0
    assert summary["tool_success_rates"]["eda"]["success_rate"] == 0.0
    assert summary["parse_mode_breakdown"]["llm_structured"] == 1
    assert summary["parse_mode_breakdown"]["repaired_json"] == 1
    assert summary["parse_mode_breakdown"]["deterministic_fallback"] == 1
    assert summary["error_counts_by_type"]["RuntimeError"] == 1


def test_tracer_sanitizes_credentials_and_pandas_objects(tmp_path: Path):
    log_file = tmp_path / "telemetry.jsonl"
    tracer = AnalyticsRequestTracer(log_path=log_file)
    df = pd.DataFrame({"email": ["alice@example.com"], "secret_col": [1]})

    tracer.emit_span(
        {
            "request_id": "req-sec-1",
            "trace_id": "tr-sec-1",
            "span_id": "sp-sec-1",
            "span_name": "insight_synthesis",
            "duration_ms": 14.5,
            "model": "gpt-4o",
            "input_tokens": 500,
            "output_tokens": 100,
            "estimated_cost_usd": estimate_cost_usd("gpt-4o", 500, 100),
            "tool_status": "ok",
            "error_type": (
                "Auth failed for sk-live-secret123456 and "
                "postgresql://admin:superpass@db.internal:5432/prod"
            ),
            "metadata": {
                "df_raw": df,
                "series_raw": df["email"],
                "api_key": "gsk_very_secret_key_99999",
                "auth_header": "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
                "safe_note": "ok",
            },
        }
    )

    raw_text = log_file.read_text(encoding="utf-8")
    assert "sk-live-secret123456" not in raw_text
    assert "superpass" not in raw_text
    assert "gsk_very_secret_key_99999" not in raw_text
    assert "eyJhbGciOiJIUzI1NiJ9" not in raw_text
    assert "alice@example.com" not in raw_text
    parsed = json.loads(raw_text.splitlines()[0])
    assert parsed["metadata"]["df_raw"] == "[REDACTED_PANDAS_OBJECT]"
    assert parsed["metadata"]["series_raw"] == "[REDACTED_PANDAS_OBJECT]"
    assert parsed["metadata"]["api_key"] == "[REDACTED]"
    assert parsed["metadata"]["safe_note"] == "ok"


def test_orchestration_nested_spans_and_hitl_telemetry(
    tmp_path: Path, sample_csv: Path
):
    log_file = tmp_path / "orch_llmops.jsonl"
    tracer = AnalyticsRequestTracer(log_path=log_file)
    toolkit = ParallelAnalysisToolkit(tracer=tracer)

    sub_res = run_parallel_analysis_subgraph(
        session_id="sess-obs-sub",
        dataset_id="ds-obs",
        file_path=str(sample_csv),
        dataset_version=0,
        toolkit=toolkit,
        checkpointer=MemorySaver(),
        tracer=tracer,
    )
    assert sub_res["status"] == "completed"

    runner = AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
        toolkit=toolkit,
        tracer=tracer,
    )
    pause_res = run_workflow_turn(
        session_id="sess-obs-hitl",
        question="Drop rows with missing Age",
        dataset_id="ds-obs",
        file_path=str(sample_csv),
        file_type="csv",
        user_id="obs-user",
        runner=runner,
    )
    assert pause_res["status"] == "pending_approval"

    resumed_res = resume_workflow_turn(
        thread_id=pause_res["thread_id"],
        decision="approved",
        user_id="obs-user",
        runner=runner,
    )
    assert resumed_res["status"] == "completed"
    assert resumed_res["dataset_version"] == 1

    traces = tracer.read_traces(limit=100)
    span_names = {t["span_name"] for t in traces}
    assert {
        "request",
        "profiler",
        "eda",
        "anomaly",
        "insight_synthesis",
        "output_validation",
        "hitl_gate",
    }.issubset(span_names)

    # Confirm child spans in subgraph nest cleanly under the subgraph root span
    sub_req_id = sub_res["request_id"]
    sub_spans = [t for t in traces if t["request_id"] == sub_req_id]
    root = next(t for t in sub_spans if t["span_name"] == "request")
    children = [t for t in sub_spans if t["span_name"] != "request"]
    assert len(children) >= 5
    assert all(c["parent_span_id"] == root["span_id"] for c in children)
    assert any(
        t["span_name"] == "hitl_gate" and t["tool_status"] == "pending_approval"
        for t in traces
    )
    assert any(
        t["span_name"] == "hitl_gate" and t["tool_status"] == "ok" for t in traces
    )


async def test_observability_endpoints_http_200(
    client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    isolated_tracer = AnalyticsRequestTracer(log_path=tmp_path / "api_obs.jsonl")
    with isolated_tracer.span(
        "request",
        request_id="api-req-1",
        session_id="api-sess-1",
        dataset_id="ds-api",
        dataset_version="v0",
        model="offline_deterministic",
    ) as sp:
        sp.parse_mode = "deterministic_fallback"
        with isolated_tracer.span(
            "profiler",
            request_id="api-req-1",
            trace_id=sp.trace_id,
            parent_span_id=sp.span_id,
            dataset_id="ds-api",
            dataset_version="v0",
        ):
            pass

    monkeypatch.setattr(obs_ep, "analytics_tracer", isolated_tracer)

    metrics_resp = await client.get("/api/v1/observability/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.json()
    assert body["total_requests"] == 1
    assert body["total_spans"] == 2
    assert "p50" in body["latency_ms"]
    assert "p95" in body["latency_ms"]
    assert "p99" in body["latency_ms"]
    assert body["parse_mode_breakdown"]["deterministic_fallback"] == 1

    traces_resp = await client.get("/api/v1/observability/traces?limit=20")
    assert traces_resp.status_code == 200
    tbody = traces_resp.json()
    assert tbody["count"] == 2
    assert len(tbody["traces"]) == 2
