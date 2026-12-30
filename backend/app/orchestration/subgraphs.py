"""
Reusable LangGraph Subgraphs for Modular Data Analysis (Day 13 + Day 14).

Provides `build_parallel_analysis_subgraph()` — a modular fan-out / fan-in
LangGraph subgraph that concurrently executes:
  1. Data Profiling (`DataProfiler`)
  2. Exploratory Data Analysis (`EDAService`)
  3. Anomaly / Data-Quality Detection (`AnomalyDetector`)
  4. Analytical Insights Synthesis (`InsightAgent`)

Each branch emits a strict Pydantic v2 `AgentMessageEnvelope` into a
merge-safe `CoordinationLedger`. The fan-in `aggregate_parallel_results` node
validates envelopes, detects/resolves cross-agent conflicts via
`resolve_conflicts()`, preserves healthy outputs on partial failures
(`coordination_status="degraded_partial"`), and synthesizes `final_report`.
"""

from __future__ import annotations

import operator
import os
import uuid
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from loguru import logger

from agents.insight_agent import InsightAgent
from agents.schemas import InsightInput
from app.memory.analysis_memory import sanitize_schema_metadata, to_python_native
from app.observability.tracer import (
    AnalyticsRequestTracer,
    analytics_tracer,
    estimate_tokens,
)
from app.orchestration.checkpointing import build_thread_config, get_checkpointer
from app.orchestration.conflict_resolver import resolve_conflicts
from app.orchestration.contracts import CoordinationLedger, build_agent_envelope
from app.orchestration.retry_policy import execute_with_bounded_retry
from app.orchestration.structured_output import (
    build_deterministic_analytics_fallback,
    parse_and_validate_analytics_output,
)
from app.orchestration.transformations import load_dataframe
from services.anomaly_detector import AnomalyDetector
from services.data_profiler import DataProfiler
from services.eda_service import EDAService


class ParallelAnalysisState(TypedDict, total=False):
    """Merge-safe state schema for the parallel data-quality & analysis subgraph."""

    session_id: str
    thread_id: str
    user_id: Optional[str]
    request_id: str
    trace_id: str
    parent_span_id: Optional[str]
    dataset_id: str
    dataset_version: int
    correlation_id: str
    active_file_path: str
    file_type: str
    question: str
    max_retries: int
    worker_timeout_seconds: Optional[float]
    schema_metadata: dict[str, Any]

    # Validation flag set before fan-out
    input_valid: bool

    # Isolated per-branch outputs (disjoint keys prevent concurrent overwrites)
    profile_result: Optional[dict[str, Any]]
    eda_result: Optional[dict[str, Any]]
    anomaly_result: Optional[dict[str, Any]]
    insights_result: Optional[dict[str, Any]]

    # Reducer-annotated shared collections (merge-safe across parallel branches)
    completed_branches: Annotated[list[str], operator.add]
    node_errors: Annotated[list[dict[str, Any]], operator.add]
    retry_events: Annotated[list[dict[str, Any]], operator.add]
    agent_messages: Annotated[list[dict[str, Any]], operator.add]
    contract_violations: Annotated[list[dict[str, Any]], operator.add]

    # Fan-in synthesized coordination outputs
    conflicts_detected: list[dict[str, Any]]
    coordination_status: str  # "complete" | "degraded_partial" | "conflict_flagged"
    final_report: Optional[dict[str, Any]]
    structured_output: Optional[dict[str, Any]]
    output_validation_errors: list[dict[str, Any]]
    route: str
    status: str  # "completed" | "partial" | "failed"
    answer: str
    data: Optional[dict[str, Any]]
    error: Optional[str]


class ParallelAnalysisToolkit:
    """
    Injectable service bundle for the parallel analysis subgraph.
    Allows swapping or mocking individual tools in unit tests cleanly.
    """

    def __init__(
        self,
        profiler: Optional[DataProfiler] = None,
        eda_service: Optional[EDAService] = None,
        anomaly_detector: Optional[AnomalyDetector] = None,
        insight_agent: Optional[InsightAgent] = None,
        tracer: Optional[AnalyticsRequestTracer] = None,
        worker_timeout_seconds: Optional[float] = 60.0,
    ) -> None:
        self.profiler = profiler or DataProfiler()
        self.eda_service = eda_service or EDAService()
        self.anomaly_detector = anomaly_detector or AnomalyDetector()
        self.insight_agent = insight_agent or InsightAgent()
        self.tracer = tracer
        self.worker_timeout_seconds = worker_timeout_seconds


def build_parallel_analysis_subgraph(
    toolkit: Optional[ParallelAnalysisToolkit] = None,
    checkpointer=None,
    tracer: Optional[AnalyticsRequestTracer] = None,
):
    """
    Build and compile the reusable fan-out / fan-in parallel analysis subgraph.

    When `checkpointer` is None, compiles without a private checkpointer so it
    inherits the parent graph's checkpointer when embedded as a node.
    Pass `checkpointer=get_checkpointer()` to invoke the subgraph standalone.
    """
    tools = toolkit or ParallelAnalysisToolkit()
    active_tracer = tracer or tools.tracer or analytics_tracer

    def prepare_parallel_inputs(state: ParallelAnalysisState) -> dict[str, Any]:
        file_path = state.get("active_file_path") or ""
        corr_id = state.get("correlation_id") or str(uuid.uuid4())
        req_id = state.get("request_id") or corr_id
        tr_id = state.get("trace_id") or corr_id
        if not file_path or not os.path.exists(file_path):
            err = {
                "node": "prepare_parallel_inputs",
                "error_type": "FileNotFoundError",
                "message": f"Active dataset file is unavailable: '{file_path}'",
                "attempts": 1,
                "recoverable": False,
            }
            return {
                "input_valid": False,
                "correlation_id": corr_id,
                "request_id": req_id,
                "trace_id": tr_id,
                "profile_result": None,
                "eda_result": None,
                "anomaly_result": None,
                "insights_result": None,
                "completed_branches": Overwrite([]),
                "node_errors": Overwrite([err]),
                "retry_events": Overwrite([]),
                "agent_messages": Overwrite([]),
                "contract_violations": Overwrite([]),
                "conflicts_detected": [],
                "coordination_status": "degraded_partial",
            }

        return {
            "input_valid": True,
            "correlation_id": corr_id,
            "request_id": req_id,
            "trace_id": tr_id,
            "profile_result": None,
            "eda_result": None,
            "anomaly_result": None,
            "insights_result": None,
            "completed_branches": Overwrite([]),
            "node_errors": Overwrite([]),
            "retry_events": Overwrite([]),
            "agent_messages": Overwrite([]),
            "contract_violations": Overwrite([]),
            "conflicts_detected": [],
            "coordination_status": "complete",
        }

    def route_fan_out(state: ParallelAnalysisState):
        if not state.get("input_valid"):
            return "aggregate_parallel_results"
        return ["run_profiling", "run_eda", "run_anomaly_detection", "run_insights"]

    def run_profiling(state: ParallelAnalysisState) -> dict[str, Any]:
        max_retries = state.get("max_retries", 2)
        dataset_id = state.get("dataset_id") or ""
        dataset_version = int(state.get("dataset_version", 0))
        session_id = state.get("session_id")
        corr_id = state.get("correlation_id") or str(uuid.uuid4())
        req_id = state.get("request_id") or corr_id
        tr_id = state.get("trace_id") or corr_id
        parent_id = state.get("parent_span_id")

        def _op():
            df = load_dataframe(
                state["active_file_path"], state.get("file_type") or None
            )
            return tools.profiler.profile(df)

        with active_tracer.span(
            "profiler",
            request_id=req_id,
            trace_id=tr_id,
            parent_span_id=parent_id,
            session_id=session_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model="deterministic_tool",
        ) as sp:
            worker_timeout = state.get(
                "worker_timeout_seconds", tools.worker_timeout_seconds
            )
            result, retries, err = execute_with_bounded_retry(
                "profiling",
                _op,
                max_retries=max_retries,
                timeout_seconds=worker_timeout,
            )
            sanitized = (
                sanitize_schema_metadata(to_python_native(result))
                if result is not None
                else None
            )
            if sanitized is None:
                sp.tool_status = "failed"
                sp.error_type = (err or {}).get("error_type", "ProfilerError")
            sp.metadata = {"attempts": len(retries)}
        if sanitized is not None:
            shape = sanitized.get("shape") or {}
            total_nulls = sum(
                int(c.get("null_count", 0))
                for c in (sanitized.get("columns") or [])
                if isinstance(c, dict)
            )
            sanitized["total_nulls"] = total_nulls
            envelope = build_agent_envelope(
                agent_name="ProfilerAgent",
                task_id=f"profiling:{session_id or 'standalone'}",
                status="ok",
                result=sanitized,
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                        "row_count": shape.get("rows"),
                        "col_count": shape.get("cols"),
                        "null_count": total_nulls,
                        "duplicate_rows": sanitized.get("duplicate_rows", 0),
                        "columns": [
                            c.get("name")
                            for c in (sanitized.get("columns") or [])
                            if isinstance(c, dict)
                        ],
                    }
                ],
                errors=[],
                confidence=1.0,
                correlation_id=corr_id,
            )
        else:
            envelope = build_agent_envelope(
                agent_name="ProfilerAgent",
                task_id=f"profiling:{session_id or 'standalone'}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                    }
                ],
                errors=[to_python_native(err)] if err else [],
                error_category=(err or {}).get("error_category") if err else None,
                confidence=0.0,
                correlation_id=corr_id,
            )

        out: dict[str, Any] = {
            "completed_branches": ["profiling"],
            "retry_events": to_python_native(retries),
            "node_errors": [to_python_native(err)] if err else [],
            "agent_messages": [to_python_native(envelope.model_dump())],
        }
        if sanitized is not None:
            out["profile_result"] = sanitized
        return out

    def run_eda(state: ParallelAnalysisState) -> dict[str, Any]:
        max_retries = state.get("max_retries", 2)
        dataset_id = state.get("dataset_id") or ""
        dataset_version = int(state.get("dataset_version", 0))
        session_id = state.get("session_id")
        corr_id = state.get("correlation_id") or str(uuid.uuid4())
        req_id = state.get("request_id") or corr_id
        tr_id = state.get("trace_id") or corr_id
        parent_id = state.get("parent_span_id")

        def _op():
            df = load_dataframe(
                state["active_file_path"], state.get("file_type") or None
            )
            return tools.eda_service.analyze(df)

        with active_tracer.span(
            "eda",
            request_id=req_id,
            trace_id=tr_id,
            parent_span_id=parent_id,
            session_id=session_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model="deterministic_tool",
        ) as sp:
            worker_timeout = state.get(
                "worker_timeout_seconds", tools.worker_timeout_seconds
            )
            result, retries, err = execute_with_bounded_retry(
                "eda",
                _op,
                max_retries=max_retries,
                timeout_seconds=worker_timeout,
            )
            native_eda = to_python_native(result) if result is not None else None
            if native_eda is None:
                sp.tool_status = "failed"
                sp.error_type = (err or {}).get("error_type", "EDAError")
            sp.metadata = {"attempts": len(retries)}
        if native_eda is not None:
            envelope = build_agent_envelope(
                agent_name="EDAAgent",
                task_id=f"eda:{session_id or 'standalone'}",
                status="ok",
                result=native_eda,
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                        "task_type": native_eda.get("task_type"),
                        "target_candidate": native_eda.get("target_candidate"),
                        "metric_keys": list(native_eda.keys()),
                    }
                ],
                errors=[],
                confidence=1.0,
                correlation_id=corr_id,
            )
        else:
            envelope = build_agent_envelope(
                agent_name="EDAAgent",
                task_id=f"eda:{session_id or 'standalone'}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                    }
                ],
                errors=[to_python_native(err)] if err else [],
                error_category=(err or {}).get("error_category") if err else None,
                confidence=0.0,
                correlation_id=corr_id,
            )

        out: dict[str, Any] = {
            "completed_branches": ["eda"],
            "retry_events": to_python_native(retries),
            "node_errors": [to_python_native(err)] if err else [],
            "agent_messages": [to_python_native(envelope.model_dump())],
        }
        if native_eda is not None:
            out["eda_result"] = native_eda
        return out

    def run_anomaly_detection(state: ParallelAnalysisState) -> dict[str, Any]:
        max_retries = state.get("max_retries", 2)
        dataset_id = state.get("dataset_id") or ""
        dataset_version = int(state.get("dataset_version", 0))
        session_id = state.get("session_id")
        corr_id = state.get("correlation_id") or str(uuid.uuid4())
        req_id = state.get("request_id") or corr_id
        tr_id = state.get("trace_id") or corr_id
        parent_id = state.get("parent_span_id")
        row_meta: dict[str, Any] = {}

        def _op():
            df = load_dataframe(
                state["active_file_path"], state.get("file_type") or None
            )
            row_meta["row_count"] = int(df.shape[0])
            row_meta["null_count"] = int(df.isna().sum().sum())
            row_meta["duplicate_rows"] = int(df.duplicated().sum())
            res = tools.anomaly_detector.detect(df)
            iso_err = (
                (res or {}).get("isolation_forest", {}).get("error")
                if isinstance(res, dict)
                else None
            )
            if iso_err and not (res.get("iqr") or res.get("zscore")):
                raise RuntimeError(iso_err)
            return res

        with active_tracer.span(
            "anomaly",
            request_id=req_id,
            trace_id=tr_id,
            parent_span_id=parent_id,
            session_id=session_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model="deterministic_tool",
        ) as sp:
            worker_timeout = state.get(
                "worker_timeout_seconds", tools.worker_timeout_seconds
            )
            result, retries, err = execute_with_bounded_retry(
                "anomaly_detection",
                _op,
                max_retries=max_retries,
                timeout_seconds=worker_timeout,
            )
            native_anom = to_python_native(result) if result is not None else None
            if native_anom is None:
                sp.tool_status = "failed"
                sp.error_type = (err or {}).get("error_type", "AnomalyError")
            sp.metadata = {"attempts": len(retries)}
        if native_anom is not None:
            envelope = build_agent_envelope(
                agent_name="AnomalyDetector",
                task_id=f"anomaly_detection:{session_id or 'standalone'}",
                status="ok",
                result=native_anom,
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                        "row_count": row_meta.get("row_count"),
                        "null_count": row_meta.get("null_count"),
                        "duplicate_rows": row_meta.get("duplicate_rows"),
                        "isolation_forest_count": (
                            (native_anom.get("isolation_forest") or {}).get("count", 0)
                        ),
                    }
                ],
                errors=[],
                confidence=1.0,
                correlation_id=corr_id,
            )
        else:
            envelope = build_agent_envelope(
                agent_name="AnomalyDetector",
                task_id=f"anomaly_detection:{session_id or 'standalone'}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                    }
                ],
                errors=[to_python_native(err)] if err else [],
                error_category=(err or {}).get("error_category") if err else None,
                confidence=0.0,
                correlation_id=corr_id,
            )

        out: dict[str, Any] = {
            "completed_branches": ["anomaly_detection"],
            "retry_events": to_python_native(retries),
            "node_errors": [to_python_native(err)] if err else [],
            "agent_messages": [to_python_native(envelope.model_dump())],
        }
        if native_anom is not None:
            out["anomaly_result"] = native_anom
        return out

    def run_insights(state: ParallelAnalysisState) -> dict[str, Any]:
        max_retries = state.get("max_retries", 2)
        dataset_id = state.get("dataset_id") or ""
        dataset_version = int(state.get("dataset_version", 0))
        session_id = state.get("session_id")
        corr_id = state.get("correlation_id") or str(uuid.uuid4())
        req_id = state.get("request_id") or corr_id
        tr_id = state.get("trace_id") or corr_id
        parent_id = state.get("parent_span_id")
        schema_meta = state.get("schema_metadata") or {}

        def _op():
            # Build lightweight metadata context without dumping raw rows
            if (
                not schema_meta
                and state.get("active_file_path")
                and os.path.exists(state["active_file_path"])
            ):
                df = load_dataframe(
                    state["active_file_path"], state.get("file_type") or None
                )
                prof_ctx = {
                    "rows": int(df.shape[0]),
                    "cols": int(df.shape[1]),
                    "duplicate_rows": int(df.duplicated().sum()),
                    "columns": [
                        {
                            "name": str(c),
                            "null_pct": round(float(df[c].isna().mean()) * 100, 2),
                        }
                        for c in df.columns
                    ],
                }
            else:
                prof_ctx = schema_meta

            eda_stub = {
                "task_type": schema_meta.get("task_type") or "",
                "target_candidate": schema_meta.get("target_column") or "",
                "skewed_columns": [],
                "high_cardinality_columns": [],
                "class_balance": {},
            }
            return tools.insight_agent.synthesize_with_envelope(
                profile=prof_ctx,
                cleaning={"actions": []},
                anomalies={"iqr": {}},
                eda=eda_stub,
                model_results=[],
                input_=InsightInput(
                    job_id=session_id or "parallel",
                    task_type=eda_stub["task_type"] or "exploratory",
                    target_column=eda_stub["target_candidate"] or "",
                ),
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                session_id=session_id,
                correlation_id=corr_id,
            )

        with active_tracer.span(
            "insight_synthesis",
            request_id=req_id,
            trace_id=tr_id,
            parent_span_id=parent_id,
            session_id=session_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model="offline_deterministic",
        ) as sp:
            worker_timeout = state.get(
                "worker_timeout_seconds", tools.worker_timeout_seconds
            )
            envelope, retries, err = execute_with_bounded_retry(
                "insights",
                _op,
                max_retries=max_retries,
                timeout_seconds=worker_timeout,
            )
            if envelope is not None and envelope.evidence:
                ev0 = envelope.evidence[0]
                if isinstance(ev0, dict):
                    sp.parse_mode = ev0.get("parse_mode")
                    if ev0.get("source") == "llm":
                        sp.model = "llm_configured"
                        sp.input_tokens = estimate_tokens(schema_meta)
                        sp.output_tokens = estimate_tokens(envelope.result)
            if envelope is None or envelope.status == "failed":
                sp.tool_status = "failed"
                sp.error_type = (err or {}).get("error_type", "InsightError")
        if envelope is None:
            envelope = build_agent_envelope(
                agent_name="InsightAgent",
                task_id=f"insights:{session_id or 'standalone'}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": dataset_version,
                        **({"session_id": session_id} if session_id else {}),
                    }
                ],
                errors=[to_python_native(err)] if err else [],
                error_category=(err or {}).get("error_category") if err else None,
                confidence=0.0,
                correlation_id=corr_id,
            )

        env_dict = to_python_native(envelope.model_dump())
        out: dict[str, Any] = {
            "retry_events": to_python_native(retries),
            "node_errors": [to_python_native(err)] if err else [],
            "agent_messages": [env_dict],
        }
        if envelope.status in ("ok", "partial"):
            out["insights_result"] = to_python_native(envelope.result)
        return out

    def aggregate_parallel_results(state: ParallelAnalysisState) -> dict[str, Any]:
        profile = state.get("profile_result")
        eda = state.get("eda_result")
        anomalies = state.get("anomaly_result")
        insights = state.get("insights_result")
        branches = list(state.get("completed_branches") or [])
        errors = list(state.get("node_errors") or [])
        retries = list(state.get("retry_events") or [])
        raw_messages = list(state.get("agent_messages") or [])
        prior_violations = list(state.get("contract_violations") or [])

        dataset_id = state.get("dataset_id") or None
        dataset_version = state.get("dataset_version")
        session_id = state.get("session_id") or None
        corr_id = state.get("correlation_id") or None

        # Validate every emitted message through the strict CoordinationLedger
        ledger = CoordinationLedger(
            expected_dataset_id=dataset_id,
            expected_session_id=session_id,
            expected_correlation_id=corr_id,
        )
        ledger.record_many(raw_messages)
        all_violations = prior_violations + ledger.contract_violations

        # Detect and deterministically resolve cross-agent conflicts
        resolution = resolve_conflicts(
            ledger.messages,
            active_dataset_id=dataset_id,
            active_dataset_version=dataset_version,
            contract_violations=all_violations,
        )

        # Core deterministic branches determine completed / partial / failed execution status
        succeeded = sum(1 for item in (profile, eda, anomalies) if item is not None)
        if succeeded == 3 and not errors:
            status = "completed"
        elif succeeded > 0:
            status = "partial"
        else:
            status = "failed"

        available_analyses = [
            name
            for name, val in (
                ("profiling", profile),
                ("eda", eda),
                ("anomaly_detection", anomalies),
                ("insights", insights),
            )
            if val is not None
        ]
        unavailable_analyses = [
            name
            for name, val in (
                ("profiling", profile),
                ("eda", eda),
                ("anomaly_detection", anomalies),
                ("insights", insights),
            )
            if val is None
        ]

        shape = (profile or {}).get("shape") or {}
        rows = shape.get("rows", "N/A")
        cols = shape.get("cols", "N/A")
        task_type = (eda or {}).get("task_type", "unknown")
        target = (eda or {}).get("target_candidate", "N/A")
        skewed = [
            s.get("column")
            for s in (eda or {}).get("skewed_columns", [])
            if isinstance(s, dict)
        ]
        high_card = [
            h.get("column")
            for h in (eda or {}).get("high_cardinality_columns", [])
            if isinstance(h, dict)
        ]
        iso_count = ((anomalies or {}).get("isolation_forest") or {}).get("count", 0)
        iqr_outliers = sum(
            int(v.get("count", 0))
            for v in ((anomalies or {}).get("iqr") or {}).values()
            if isinstance(v, dict)
        )

        summary_lines = [
            "### Parallel Analysis Summary "
            f"({status} | coordination={resolution.coordination_status})",
            f"- **Branches completed:** {', '.join(branches) if branches else 'none'}",
        ]
        if profile is not None:
            summary_lines.append(
                f"- **Profile:** {rows} rows × {cols} columns, "
                f"{profile.get('duplicate_rows', 0)} duplicate rows, "
                f"{profile.get('memory_mb', 0)} MB"
            )
        if eda is not None:
            summary_lines.append(
                f"- **EDA:** task=`{task_type}`, target=`{target}`, "
                f"skewed={skewed or 'none'}, high_cardinality={high_card or 'none'}"
            )
        if anomalies is not None:
            summary_lines.append(
                f"- **Anomalies:** {iqr_outliers} IQR outlier cells, "
                f"{iso_count} Isolation Forest anomalous rows"
            )
        if insights is not None:
            ins_text = (
                insights.get("findings")
                or insights.get("executive_summary")
                or "Generated"
            )
            summary_lines.append(f"- **Insights:** {ins_text}")
        if unavailable_analyses:
            summary_lines.append(
                f"- **Unavailable analyses:** {', '.join(unavailable_analyses)}"
            )
        if resolution.conflicts_detected:
            summary_lines.append(
                f"- **Conflicts flagged ({len(resolution.conflicts_detected)}):** "
                + "; ".join(resolution.review_warnings)
            )
        if errors:
            err_desc = "; ".join(f"{e.get('node')}: {e.get('message')}" for e in errors)
            summary_lines.append(f"- **Diagnostics / Partial Errors:** {err_desc}")

        ins_raw = (insights or {}).get("raw_structured_text")
        ins_val_errors = list((insights or {}).get("output_validation_errors") or [])
        safe_ds_id = dataset_id or session_id or "dataset"
        if ins_raw is not None:
            structured_resp, parse_errors = parse_and_validate_analytics_output(
                ins_raw,
                dataset_id=safe_ds_id,
                dataset_version=dataset_version,
                profile_result=profile,
                eda_result=eda,
                anomaly_result=anomalies,
                conflicts=resolution.conflicts_detected,
                coordination_status=resolution.coordination_status,
                unavailable_analyses=unavailable_analyses,
                requires_human_approval=False,
            )
            output_validation_errors = ins_val_errors + parse_errors
        else:
            has_any_core = any(x is not None for x in (profile, eda, anomalies))
            fb_mode = (
                "short_circuit_degraded"
                if (
                    resolution.coordination_status == "degraded_partial"
                    and not has_any_core
                )
                else "deterministic_fallback"
            )
            structured_resp = build_deterministic_analytics_fallback(
                dataset_id=safe_ds_id,
                dataset_version=dataset_version,
                profile_result=profile,
                eda_result=eda,
                anomaly_result=anomalies,
                conflicts=resolution.conflicts_detected,
                coordination_status=resolution.coordination_status,
                unavailable_analyses=unavailable_analyses,
                requires_human_approval=False,
                parse_mode=fb_mode,
            )
            output_validation_errors = ins_val_errors

        structured_dict = to_python_native(structured_resp.model_dump())
        output_val_native = to_python_native(output_validation_errors)

        active_tracer.emit_span(
            {
                "request_id": state.get("request_id") or corr_id or str(uuid.uuid4()),
                "trace_id": state.get("trace_id") or corr_id or str(uuid.uuid4()),
                "span_id": uuid.uuid4().hex[:16],
                "parent_span_id": state.get("parent_span_id"),
                "session_id": session_id,
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "model": "deterministic_tool",
                "span_name": "output_validation",
                "duration_ms": 0.1,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
                "tool_status": (
                    "partial"
                    if status == "partial"
                    else ("failed" if status == "failed" else "ok")
                ),
                "parse_mode": structured_resp.parse_mode,
                "error_type": (
                    "output_validation_error" if output_validation_errors else None
                ),
                "metadata": {
                    "coordination_status": resolution.coordination_status,
                    "conflicts_count": len(resolution.conflicts_detected),
                    "unavailable_analyses": unavailable_analyses,
                },
            }
        )

        final_report = to_python_native(
            {
                "coordination_status": resolution.coordination_status,
                "execution_status": status,
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "available_analyses": available_analyses,
                "unavailable_analyses": unavailable_analyses,
                "canonical_facts": resolution.canonical_facts,
                "adjusted_confidences": resolution.adjusted_confidences,
                "conflicts_detected": resolution.conflicts_detected,
                "contract_violations": all_violations,
                "review_warnings": resolution.review_warnings,
                "structured_output": structured_dict,
                "output_validation_errors": output_val_native,
                "summary": "\n".join(summary_lines),
            }
        )

        aggregated = to_python_native(
            {
                "analysis": "parallel_multi_agent",
                "branches_completed": branches,
                "coordination_status": resolution.coordination_status,
                "profile": profile,
                "eda": eda,
                "anomalies": anomalies,
                "insights": insights,
                "final_report": final_report,
                "structured_output": structured_dict,
                "output_validation_errors": output_val_native,
                "conflicts_detected": resolution.conflicts_detected,
                "contract_violations": all_violations,
                "adjusted_confidences": resolution.adjusted_confidences,
                "errors": errors,
                "retry_events": retries,
                "retries_performed": len([r for r in retries if r.get("will_retry")]),
            }
        )

        logger.info(
            f"[parallel_subgraph] status={status} "
            f"coordination={resolution.coordination_status} "
            f"branches={branches} conflicts={len(resolution.conflicts_detected)} "
            f"errors={len(errors)}"
        )

        # Preserve validated messages via Overwrite so
        # aggregate_parallel_results reflects the final ledger.
        return {
            "route": "DEEP_ANALYSIS",
            "status": status,
            "coordination_status": resolution.coordination_status,
            "conflicts_detected": resolution.conflicts_detected,
            "contract_violations": Overwrite(to_python_native(all_violations)),
            "agent_messages": Overwrite(ledger.serialized_messages()),
            "final_report": final_report,
            "structured_output": structured_dict,
            "output_validation_errors": output_val_native,
            "answer": "\n".join(summary_lines),
            "data": aggregated,
            "error": errors[0]["message"] if (status == "failed" and errors) else None,
        }

    sg = StateGraph(ParallelAnalysisState)
    sg.add_node("prepare_parallel_inputs", prepare_parallel_inputs)
    sg.add_node("run_profiling", run_profiling)
    sg.add_node("run_eda", run_eda)
    sg.add_node("run_anomaly_detection", run_anomaly_detection)
    sg.add_node("run_insights", run_insights)
    sg.add_node("aggregate_parallel_results", aggregate_parallel_results)

    sg.add_edge(START, "prepare_parallel_inputs")
    sg.add_conditional_edges(
        "prepare_parallel_inputs",
        route_fan_out,
        {
            "run_profiling": "run_profiling",
            "run_eda": "run_eda",
            "run_anomaly_detection": "run_anomaly_detection",
            "run_insights": "run_insights",
            "aggregate_parallel_results": "aggregate_parallel_results",
        },
    )
    sg.add_edge("run_profiling", "aggregate_parallel_results")
    sg.add_edge("run_eda", "aggregate_parallel_results")
    sg.add_edge("run_anomaly_detection", "aggregate_parallel_results")
    sg.add_edge("run_insights", "aggregate_parallel_results")
    sg.add_edge("aggregate_parallel_results", END)

    return sg.compile(checkpointer=checkpointer)


def run_parallel_analysis_subgraph(
    *,
    session_id: str,
    dataset_id: str,
    file_path: str,
    file_type: str = "csv",
    question: str = "Run comprehensive analysis",
    user_id: Optional[str] = None,
    dataset_version: int = 0,
    max_retries: int = 2,
    toolkit: Optional[ParallelAnalysisToolkit] = None,
    checkpointer=None,
    tracer: Optional[AnalyticsRequestTracer] = None,
) -> dict[str, Any]:
    """
    Convenience entrypoint to invoke the reusable parallel analysis subgraph
    directly with strict `thread_id` checkpointing.
    """
    cp = checkpointer if checkpointer is not None else get_checkpointer()
    active_tracer = tracer or (toolkit.tracer if toolkit else None) or analytics_tracer
    config = build_thread_config(session_id=session_id, user_id=user_id)
    thread_id = config["configurable"]["thread_id"]
    graph = build_parallel_analysis_subgraph(
        toolkit=toolkit, checkpointer=cp, tracer=active_tracer
    )
    tctx = active_tracer.new_trace_context()

    with active_tracer.span(
        "request",
        request_id=tctx["request_id"],
        trace_id=tctx["trace_id"],
        session_id=session_id,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        model="offline_deterministic",
    ) as root_sp:
        result = graph.invoke(
            {
                "session_id": session_id,
                "thread_id": thread_id,
                "user_id": user_id,
                "request_id": tctx["request_id"],
                "trace_id": tctx["trace_id"],
                "parent_span_id": root_sp.span_id,
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "correlation_id": str(uuid.uuid4()),
                "active_file_path": file_path,
                "file_type": file_type,
                "question": question,
                "max_retries": max_retries,
            },
            config=config,
        )
        root_sp.tool_status = (
            "partial"
            if result.get("status") == "partial"
            else ("failed" if result.get("status") == "failed" else "ok")
        )
        so = result.get("structured_output") or {}
        if isinstance(so, dict):
            root_sp.parse_mode = so.get("parse_mode")

    return {
        "status": result.get("status", "completed"),
        "coordination_status": result.get("coordination_status", "complete"),
        "thread_id": thread_id,
        "session_id": session_id,
        "request_id": tctx["request_id"],
        "route": result.get("route", "DEEP_ANALYSIS"),
        "answer": result.get("answer", ""),
        "data": result.get("data"),
        "final_report": result.get("final_report"),
        "structured_output": result.get("structured_output"),
        "output_validation_errors": result.get("output_validation_errors", []),
        "agent_messages": result.get("agent_messages", []),
        "conflicts_detected": result.get("conflicts_detected", []),
        "contract_violations": result.get("contract_violations", []),
        "completed_branches": result.get("completed_branches", []),
        "node_errors": result.get("node_errors", []),
        "retry_events": result.get("retry_events", []),
        "error": result.get("error"),
    }
