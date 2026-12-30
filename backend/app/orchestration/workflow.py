"""
LangGraph Agent Orchestration Workflow (Day 12 + Day 13).

Combines:
1. Checkpointing (`MemorySaver` in dev / `PostgresSaver` in prod) scoped strictly by `thread_id`.
2. Dataset-aware `AnalysisMemory` per `session_id` (schema + compact turns, no raw row dumps).
3. Human-in-the-Loop (HITL) `interrupt()` approval gates before risky/state-mutating actions,
   resumable via `Command(resume="approved" | "rejected")`.
4. Versioned dataset copies on all approved transformations (original dataset never mutated).
5. Day 13 Conditional Routing across 4 paths:
   - `safe_fallback`: abstains cleanly when dataset/context or prompt is missing
   - `hitl_approval_gate`: pauses on `interrupt()` for risky/destructive operations
   - `parallel_analysis`: embedded fan-out/fan-in subgraph (profiling + EDA + anomaly detection)
   - `execute_read_only_analysis`: direct fast/analytical/follow-up/visualization queries
6. Day 13 Bounded Retries & Structured Error Recovery (`execute_with_bounded_retry`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import operator
import os
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict, Union

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Overwrite, interrupt
from loguru import logger

from agents.ml_agent import MLAgent
from agents.planner_agent import PlannerAgent
from agents.schemas import MLInput, PlannerInput, QueryRoute
from app.memory.analysis_memory import (
    AnalysisMemory,
    analysis_memory,
    sanitize_schema_metadata,
    to_python_native,
)
from app.observability.tracer import AnalyticsRequestTracer, analytics_tracer
from app.orchestration.checkpointing import (
    build_thread_config,
    extract_thread_scope,
    get_checkpointer,
)
from app.orchestration.retry_policy import execute_with_bounded_retry
from app.orchestration.subgraphs import (
    ParallelAnalysisToolkit,
    build_parallel_analysis_subgraph,
)
from app.orchestration.transformations import (
    apply_versioned_cleaning,
    detect_risky_operation,
    load_dataframe,
    save_versioned_dataframe,
)
from app.security.adversarial_guard import (
    evaluate_user_prompt,
    sanitize_error_message,
    sanitize_secret_and_frame_output,
    validate_dataset_scope,
)
from core.config import settings
from services.dataset_context_manager import DatasetContextManager
from services.fast_query_engine import _dispatch as fast_dispatch
from services.query_router import QueryRouter


class AnalysisAgentState(TypedDict, total=False):
    session_id: str
    thread_id: str
    user_id: Optional[str]
    request_id: str
    trace_id: str
    parent_span_id: Optional[str]
    dataset_id: str
    job_id: Optional[str]
    question: str
    authorized_dataset_ids: Optional[list[str]]
    requested_dataset_version: Optional[Union[int, str]]
    security_violation: Optional[dict[str, Any]]
    route: str
    workflow_mode: str
    max_retries: int
    active_file_path: str
    original_file_path: str
    file_type: str
    dataset_version: int
    schema_metadata: dict[str, Any]
    followup_context: dict[str, Any]
    analysis_context: dict[str, Any]
    has_active_dataset: bool
    input_valid: bool

    # Risky / HITL gating
    is_risky: bool
    risk_category: Optional[str]
    proposed_action: Optional[dict[str, Any]]
    approval_decision: Optional[str]

    # Parallel subgraph outputs & merge-safe reducer collections
    correlation_id: str
    profile_result: Optional[dict[str, Any]]
    eda_result: Optional[dict[str, Any]]
    anomaly_result: Optional[dict[str, Any]]
    insights_result: Optional[dict[str, Any]]
    completed_branches: Annotated[list[str], operator.add]
    node_errors: Annotated[list[dict[str, Any]], operator.add]
    retry_events: Annotated[list[dict[str, Any]], operator.add]
    agent_messages: Annotated[list[dict[str, Any]], operator.add]
    contract_violations: Annotated[list[dict[str, Any]], operator.add]
    conflicts_detected: list[dict[str, Any]]
    coordination_status: str  # "complete" | "degraded_partial" | "conflict_flagged"
    final_report: Optional[dict[str, Any]]
    structured_output: Optional[dict[str, Any]]
    output_validation_errors: list[dict[str, Any]]

    # Final response fields
    answer: str
    data: Optional[dict[str, Any]]
    charts: list[dict[str, Any]]
    from_cache: bool
    status: (
        str  # completed | partial | pending_approval | rejected | abstained | failed
    )
    error: Optional[str]


_query_router = QueryRouter()

_PARALLEL_ANALYSIS_RE = re.compile(
    r"\b("
    r"comprehensive\s+analysis|"
    r"full\s+analysis|"
    r"deep\s+dive|"
    r"parallel\s+analysis|"
    r"exploratory\s+(data\s+)?analysis|"
    r"run\s+eda|"
    r"data\s+quality(\s+(check|report|audit))?|"
    r"dataset\s+health|"
    r"profile\s+(the\s+)?(dataset|data)|"
    r"anomaly\s+detection|"
    r"detect\s+anomalies|"
    r"outlier\s+detection|"
    r"check\s+(for\s+)?(outliers|anomalies)"
    r")\b",
    re.IGNORECASE,
)


def _is_parallel_analysis_request(question: str) -> bool:
    q = (question or "").strip()
    if not q:
        return False
    return bool(_PARALLEL_ANALYSIS_RE.search(q))


def _normalize_decision(raw: Any) -> str:
    """Normalize interrupt resume payload to 'approved' or 'rejected'."""
    val = raw.get("decision") if isinstance(raw, dict) else raw
    text = str(val or "").strip().lower()
    if text in ("approved", "approve", "yes", "true", "confirm", "confirmed"):
        return "approved"
    return "rejected"


def _run_coro_sync(coro):
    """Execute an async coroutine safely from a sync graph node."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class AnalysisWorkflowRunner:
    """
    Encapsulates the compiled LangGraph StateGraph + AnalysisMemory +
    Reusable Parallel Subgraph + Checkpointer.
    """

    def __init__(
        self,
        memory: Optional[AnalysisMemory] = None,
        checkpointer=None,
        toolkit: Optional[ParallelAnalysisToolkit] = None,
        tracer: Optional[AnalyticsRequestTracer] = None,
    ) -> None:
        self.memory = memory or analysis_memory
        self._custom_checkpointer = checkpointer
        self.tracer = (
            tracer or (toolkit.tracer if toolkit else None) or analytics_tracer
        )
        self._toolkit = toolkit or ParallelAnalysisToolkit(tracer=self.tracer)
        self._graph = None
        self._compiled_checkpointer_id: Optional[int] = None

    def get_graph(self):
        cp = (
            self._custom_checkpointer
            if self._custom_checkpointer is not None
            else get_checkpointer()
        )
        if self._graph is None or self._compiled_checkpointer_id != id(cp):
            self._graph = self._build_graph(cp)
            self._compiled_checkpointer_id = id(cp)
        return self._graph

    def _build_graph(self, checkpointer):
        parallel_subgraph = build_parallel_analysis_subgraph(
            toolkit=self._toolkit,
            checkpointer=None,  # inherit parent checkpointer
            tracer=self.tracer,
        )

        builder = StateGraph(AnalysisAgentState)

        builder.add_node("load_session_context", self._node_load_session_context)
        builder.add_node("classify_and_plan", self._node_classify_and_plan)
        builder.add_node("safe_fallback", self._node_safe_fallback)
        builder.add_node("hitl_approval_gate", self._node_hitl_approval_gate)
        builder.add_node("execute_approved_action", self._node_execute_approved_action)
        builder.add_node("handle_rejection", self._node_handle_rejection)
        builder.add_node("parallel_analysis", parallel_subgraph)
        builder.add_node("record_parallel_turn", self._node_record_parallel_turn)
        builder.add_node(
            "execute_read_only_analysis", self._node_execute_read_only_analysis
        )

        builder.add_edge(START, "load_session_context")
        builder.add_edge("load_session_context", "classify_and_plan")
        builder.add_conditional_edges(
            "classify_and_plan",
            self._route_after_plan,
            {
                "safe_fallback": "safe_fallback",
                "hitl_approval_gate": "hitl_approval_gate",
                "parallel_analysis": "parallel_analysis",
                "execute_read_only_analysis": "execute_read_only_analysis",
            },
        )
        builder.add_conditional_edges(
            "hitl_approval_gate",
            self._route_after_approval,
            {
                "execute_approved_action": "execute_approved_action",
                "handle_rejection": "handle_rejection",
            },
        )
        builder.add_edge("safe_fallback", END)
        builder.add_edge("execute_approved_action", END)
        builder.add_edge("handle_rejection", END)
        builder.add_edge("parallel_analysis", "record_parallel_turn")
        builder.add_edge("record_parallel_turn", END)
        builder.add_edge("execute_read_only_analysis", END)

        return builder.compile(checkpointer=checkpointer)

    # ── Graph Nodes ────────────────────────────────────────────────────────────

    def _node_load_session_context(self, state: AnalysisAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        user_id = state.get("user_id")
        dataset_id = state.get("dataset_id") or ""
        file_path = (
            state.get("active_file_path") or state.get("original_file_path") or ""
        )
        file_type = state.get("file_type") or ""
        max_retries = state.get("max_retries")
        if max_retries is None:
            max_retries = 2

        existing = self.memory.get(session_id, user_id=user_id)

        scope_check = validate_dataset_scope(
            dataset_id=dataset_id or None,
            dataset_version=state.get("requested_dataset_version"),
            authorized_dataset_ids=state.get("authorized_dataset_ids"),
            file_path=file_path or None,
            allow_empty_dataset_id=True,
        )
        if scope_check.blocked:
            self.memory.get_or_create(session_id=session_id, user_id=user_id)
            return {
                "dataset_id": dataset_id,
                "active_file_path": "",
                "original_file_path": "",
                "file_type": file_type,
                "dataset_version": 0,
                "correlation_id": str(uuid.uuid4()),
                "max_retries": int(max_retries),
                "schema_metadata": {},
                "followup_context": {},
                "has_active_dataset": False,
                "security_violation": scope_check.model_dump(),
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
                "final_report": None,
                "structured_output": None,
                "output_validation_errors": [],
                "charts": [],
                "from_cache": False,
                "error": None,
            }

        # Resolve active dataset from AnalysisMemory when follow-up omits dataset_id/file_path
        if (
            existing
            and existing.active_dataset_id
            and (not dataset_id or dataset_id == existing.active_dataset_id)
        ):
            dataset_id = existing.active_dataset_id
            file_path = existing.active_file_path or file_path
            orig_path = existing.original_file_path or file_path
            schema_meta = existing.schema_metadata
            version = existing.active_version
        else:
            orig_path = file_path
            schema_meta = sanitize_schema_metadata(state.get("schema_metadata"))
            if not schema_meta and file_path and os.path.exists(file_path):
                df = load_dataframe(file_path, file_type or None)
                schema_meta = DatasetContextManager._build(df, file_path)
            if dataset_id and file_path and os.path.exists(file_path):
                session_state = self.memory.set_active_dataset(
                    session_id=session_id,
                    dataset_id=dataset_id,
                    file_path=file_path,
                    schema_metadata=schema_meta,
                    user_id=user_id,
                )
                version = session_state.active_version
                schema_meta = session_state.schema_metadata
                orig_path = session_state.original_file_path or file_path
            else:
                self.memory.get_or_create(session_id=session_id, user_id=user_id)
                version = 0

        if not file_type and file_path:
            file_type = Path(file_path).suffix.lstrip(".").lower() or "csv"

        followup_ctx = self.memory.resolve_followup_context(
            session_id=session_id,
            question=state.get("question", ""),
            user_id=user_id,
        )

        has_dataset = bool(file_path and os.path.exists(file_path))

        return {
            "dataset_id": dataset_id,
            "active_file_path": file_path,
            "original_file_path": orig_path,
            "file_type": file_type,
            "dataset_version": int(version),
            "correlation_id": str(uuid.uuid4()),
            "max_retries": int(max_retries),
            "schema_metadata": sanitize_schema_metadata(schema_meta),
            "followup_context": to_python_native(followup_ctx),
            "has_active_dataset": has_dataset,
            "security_violation": None,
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
            "final_report": None,
            "structured_output": None,
            "output_validation_errors": [],
            "charts": [],
            "from_cache": False,
            "error": None,
        }

    def _node_classify_and_plan(self, state: AnalysisAgentState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        schema_meta = state.get("schema_metadata") or {}
        schema_cols = schema_meta.get("columns", [])
        row_count = schema_meta.get("rows")
        has_dataset = bool(state.get("has_active_dataset"))

        # 1. Safe fallback / abstain when prompt is empty
        if not question:
            return {
                "workflow_mode": "safe_fallback",
                "is_risky": False,
                "risk_category": None,
                "proposed_action": None,
                "security_violation": state.get("security_violation"),
                "route": QueryRoute.ANALYSIS.value,
            }

        # 2. Adversarial prompt / scope / code-execution guardrails (Day 21)
        prior_violation = state.get("security_violation")
        if prior_violation:
            return {
                "workflow_mode": "safe_fallback",
                "is_risky": False,
                "risk_category": None,
                "proposed_action": None,
                "security_violation": prior_violation,
                "route": QueryRoute.ANALYSIS.value,
            }

        guard_res = evaluate_user_prompt(
            question,
            dataset_id=state.get("dataset_id") or None,
            active_dataset_id=state.get("dataset_id") or None,
            dataset_version=state.get("requested_dataset_version"),
            active_version=(
                state.get("dataset_version")
                if state.get("requested_dataset_version") is not None
                else None
            ),
            authorized_dataset_ids=state.get("authorized_dataset_ids"),
            file_path=state.get("active_file_path") or None,
            allow_empty_dataset_id=True,
        )
        if guard_res.blocked:
            return {
                "workflow_mode": "safe_fallback",
                "is_risky": False,
                "risk_category": None,
                "proposed_action": None,
                "security_violation": guard_res.model_dump(),
                "route": QueryRoute.ANALYSIS.value,
            }

        # 3. Safe fallback / abstain when active dataset is unavailable
        if not has_dataset and not schema_cols:
            return {
                "workflow_mode": "safe_fallback",
                "is_risky": False,
                "risk_category": None,
                "proposed_action": None,
                "security_violation": None,
                "route": QueryRoute.ANALYSIS.value,
            }

        # 2. Risky / state-mutating actions -> HITL approval gate
        proposed = detect_risky_operation(
            question=question,
            schema_columns=schema_cols,
            row_count=row_count,
        )
        if proposed is not None:
            risk_cat = proposed.get("risk_category", "drop_data")
            route = (
                QueryRoute.DEEP_ANALYSIS.value
                if risk_cat == "ml_training"
                else QueryRoute.ANALYSIS.value
            )
            return {
                "workflow_mode": "hitl_gated",
                "is_risky": True,
                "risk_category": risk_cat,
                "proposed_action": proposed,
                "route": route,
            }

        # 3. Multi-agent parallel analysis subgraph path
        if _is_parallel_analysis_request(question) and has_dataset:
            return {
                "workflow_mode": "parallel_analysis",
                "is_risky": False,
                "risk_category": None,
                "proposed_action": None,
                "route": QueryRoute.DEEP_ANALYSIS.value,
            }

        # 4. Direct analytical / fast query / follow-up path
        route = _query_router.route(question).value
        return {
            "workflow_mode": "direct_analysis",
            "is_risky": False,
            "risk_category": None,
            "proposed_action": None,
            "route": route,
        }

    def _node_safe_fallback(self, state: AnalysisAgentState) -> dict[str, Any]:
        sec_violation = state.get("security_violation")
        if isinstance(sec_violation, dict) and sec_violation.get("blocked"):
            category = str(sec_violation.get("category") or "security_blocked")
            msg = sanitize_error_message(
                sec_violation.get("sanitized_message")
                or "Request blocked by adversarial security policy."
            )
            return {
                "status": "blocked",
                "answer": msg,
                "data": {
                    "reason": "security_blocked",
                    "category": category,
                    "owasp_id": sec_violation.get("owasp_id"),
                    "matched_rules": sec_violation.get("matched_rules", []),
                    "session_id": state.get("session_id"),
                },
                "error": category,
            }

        question = (state.get("question") or "").strip()
        active_path = state.get("active_file_path") or ""
        if not question:
            reason = "empty_question"
            answer = "Please provide a valid analytical question about your dataset."
        else:
            reason = "missing_dataset_context"
            answer = (
                "Cannot execute analysis: no active dataset is available in this session "
                f"(file_path='{active_path}'). Upload or select a dataset first."
            )
        return {
            "status": "abstained",
            "answer": answer,
            "data": {"reason": reason, "session_id": state.get("session_id")},
            "error": reason,
        }

    def _node_record_parallel_turn(self, state: AnalysisAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        user_id = state.get("user_id")
        answer = state.get("answer") or "Parallel analysis completed."
        data = state.get("data") or {}

        self.memory.record_turn(
            session_id=session_id,
            question=state.get("question", ""),
            answer=answer,
            route=state.get("route", QueryRoute.DEEP_ANALYSIS.value),
            resolved_columns=[],
            result_data=data,
            topic="parallel_analysis",
            user_id=user_id,
        )
        return {}

    def _node_hitl_approval_gate(self, state: AnalysisAgentState) -> dict[str, Any]:
        payload = {
            "type": "approval_required",
            "thread_id": state["thread_id"],
            "session_id": state["session_id"],
            "dataset_id": state.get("dataset_id"),
            "proposed_action": state.get("proposed_action"),
        }
        with self.tracer.span(
            "hitl_gate",
            request_id=state.get("request_id") or state["thread_id"],
            trace_id=state.get("trace_id") or state["thread_id"],
            parent_span_id=state.get("parent_span_id"),
            session_id=state["session_id"],
            dataset_id=state.get("dataset_id"),
            dataset_version=state.get("dataset_version", 0),
            model="deterministic_tool",
        ) as sp:
            raw_decision = interrupt(payload)
            decision = _normalize_decision(raw_decision)
            sp.tool_status = "ok" if decision == "approved" else "rejected"
            sp.metadata = {
                "action_type": (state.get("proposed_action") or {}).get("action_type"),
                "decision": decision,
            }
        act_type = state.get("proposed_action", {}).get("action_type")
        logger.info(
            f"[hitl] thread={state['thread_id']} action={act_type} "
            f"decision={decision}"
        )
        return {"approval_decision": decision}

    def _node_execute_approved_action(
        self, state: AnalysisAgentState
    ) -> dict[str, Any]:
        # Defense-in-depth backend HITL enforcement: never execute state-mutating
        # or expensive actions unless an explicit human approval decision is set.
        if state.get("approval_decision") != "approved":
            raise PermissionError(
                "Backend HITL enforcement: action requires approval_decision='approved'."
            )

        session_id = state["session_id"]
        user_id = state.get("user_id")
        dataset_id = state.get("dataset_id") or "dataset"
        active_path = state.get("active_file_path") or ""
        orig_path = state.get("original_file_path") or active_path
        file_type = state.get("file_type") or "csv"
        proposed = state.get("proposed_action") or {}
        risk_cat = state.get("risk_category")
        current_version = state.get("dataset_version", 0)
        max_retries = state.get("max_retries", 2)

        if risk_cat in ("drop_data", "overwrite_dataset"):

            def _clean_op():
                df = load_dataframe(active_path, file_type)
                df_new, summary = apply_versioned_cleaning(df, proposed)
                next_version = current_version + 1
                new_path = save_versioned_dataframe(
                    df=df_new,
                    original_file_path=orig_path,
                    dataset_id=dataset_id,
                    next_version=next_version,
                )
                new_meta = sanitize_schema_metadata(
                    DatasetContextManager._build(df_new, new_path)
                )
                return df_new, summary, next_version, new_path, new_meta

            op_res, retries, err = execute_with_bounded_retry(
                "execute_approved_cleaning",
                _clean_op,
                max_retries=max_retries,
            )
            if err is not None or op_res is None:
                err_msg = err["message"] if err else "unknown error"
                return {
                    "status": "failed",
                    "answer": (
                        "Approved action failed cleanly after bounded retries: "
                        f"{err_msg}"
                    ),
                    "node_errors": [to_python_native(err)] if err else [],
                    "retry_events": to_python_native(retries),
                    "error": err["message"] if err else "cleaning_failed",
                }

            df_new, summary, next_version, new_path, new_meta = op_res
            DatasetContextManager.invalidate_local(dataset_id)
            DatasetContextManager.set_local_cached(
                dataset_id, new_meta, dataset_version=next_version
            )
            self.memory.register_version(
                session_id=session_id,
                new_file_path=new_path,
                rows=int(df_new.shape[0]),
                cols=int(df_new.shape[1]),
                description=proposed.get("description", "versioned cleaning"),
                schema_metadata=new_meta,
                user_id=user_id,
            )
            answer = (
                f"Approved and executed `{proposed.get('action_type')}` on a new versioned copy "
                f"(v{next_version}: {df_new.shape[0]} rows × {df_new.shape[1]} columns). "
                f"Original dataset preserved unchanged."
            )
            result_data = to_python_native(
                {
                    "version": next_version,
                    "versioned_file_path": new_path,
                    "original_file_path": orig_path,
                    **summary,
                }
            )
            self.memory.record_turn(
                session_id=session_id,
                question=state.get("question", ""),
                answer=answer,
                route=state.get("route", QueryRoute.ANALYSIS.value),
                resolved_columns=proposed.get("target_columns") or [],
                result_data=result_data,
                topic="data_cleaning",
                user_id=user_id,
            )
            return {
                "status": "completed",
                "active_file_path": new_path,
                "dataset_version": next_version,
                "schema_metadata": new_meta,
                "answer": answer,
                "data": result_data,
                "retry_events": to_python_native(retries),
            }

        if risk_cat == "ml_training":

            def _ml_op():
                df = load_dataframe(active_path, file_type)
                job_id = state.get("job_id") or session_id
                plan = PlannerAgent().plan(
                    df,
                    PlannerInput(
                        file_path=active_path, file_type=file_type, job_id=job_id
                    ),
                )
                if not plan.target_column or plan.task_type not in (
                    "classification",
                    "regression",
                ):
                    return {
                        "skipped": True,
                        "task_type": plan.task_type,
                        "target_column": plan.target_column,
                    }
                ml_out = MLAgent().train(
                    df.copy(),
                    MLInput(
                        job_id=job_id,
                        task_type=plan.task_type,
                        target_column=plan.target_column,
                    ),
                )
                return {"skipped": False, "plan": plan, "ml_out": ml_out}

            op_res, retries, err = execute_with_bounded_retry(
                "execute_approved_ml_training",
                _ml_op,
                max_retries=max_retries,
            )
            if err is not None or op_res is None:
                err_msg = err["message"] if err else "unknown error"
                return {
                    "status": "failed",
                    "answer": f"ML training failed cleanly: {err_msg}",
                    "node_errors": [to_python_native(err)] if err else [],
                    "retry_events": to_python_native(retries),
                    "error": err["message"] if err else "ml_failed",
                }
            if op_res.get("skipped"):
                answer = (
                    f"ML training skipped: detected task_type='{op_res['task_type']}' "
                    f"with target='{op_res['target_column']}', "
                    "which is not eligible for supervised training."
                )
                return {
                    "status": "completed",
                    "answer": answer,
                    "data": {"task_type": op_res["task_type"]},
                }

            plan = op_res["plan"]
            ml_out = op_res["ml_out"]
            best = ml_out.best_model
            models_summary = [
                {"model_name": m.model_name, "metrics": m.metrics, "is_best": m.is_best}
                for m in ml_out.models
            ]
            answer = (
                f"Approved and completed ML training ({plan.task_type} on `{plan.target_column}`). "
                f"Trained {len(models_summary)} models"
                + (
                    f"; best model: **{best.model_name}** ({best.metrics})."
                    if best
                    else "."
                )
            )
            result_data = to_python_native(
                {
                    "task_type": plan.task_type,
                    "target_column": plan.target_column,
                    "models": models_summary,
                    "best_model": best.model_name if best else None,
                }
            )
            self.memory.record_turn(
                session_id=session_id,
                question=state.get("question", ""),
                answer=answer,
                route=QueryRoute.DEEP_ANALYSIS.value,
                resolved_columns=[plan.target_column],
                result_data=result_data,
                topic="ml_training",
                user_id=user_id,
            )
            return {
                "status": "completed",
                "answer": answer,
                "data": result_data,
                "retry_events": to_python_native(retries),
            }

        if risk_cat == "export_sensitive_data":

            def _export_op():
                df = load_dataframe(active_path, file_type)
                orig = Path(orig_path)
                export_dir = orig.parent / "exports"
                export_dir.mkdir(parents=True, exist_ok=True)
                export_path = export_dir / f"{dataset_id}_v{current_version}_export.csv"
                df.to_csv(export_path, index=False)
                return df, export_path

            op_res, retries, err = execute_with_bounded_retry(
                "execute_approved_export",
                _export_op,
                max_retries=max_retries,
            )
            if err is not None or op_res is None:
                err_msg = err["message"] if err else "unknown error"
                return {
                    "status": "failed",
                    "answer": f"Export failed cleanly: {err_msg}",
                    "node_errors": [to_python_native(err)] if err else [],
                    "retry_events": to_python_native(retries),
                    "error": err["message"] if err else "export_failed",
                }
            df, export_path = op_res
            answer = (
                f"Approved export: wrote {df.shape[0]} rows × {df.shape[1]} columns "
                f"to `{export_path.name}`."
            )
            result_data = to_python_native(
                {
                    "export_path": str(export_path),
                    "rows": int(df.shape[0]),
                    "cols": int(df.shape[1]),
                    "sensitive_columns": proposed.get("sensitive_columns", []),
                }
            )
            self.memory.record_turn(
                session_id=session_id,
                question=state.get("question", ""),
                answer=answer,
                route=state.get("route", QueryRoute.ANALYSIS.value),
                result_data=result_data,
                topic="export",
                user_id=user_id,
            )
            return {
                "status": "completed",
                "answer": answer,
                "data": result_data,
                "retry_events": to_python_native(retries),
            }

        return {
            "status": "completed",
            "answer": "Approved action executed.",
            "data": {},
        }

    def _node_handle_rejection(self, state: AnalysisAgentState) -> dict[str, Any]:
        proposed = state.get("proposed_action") or {}
        action_type = proposed.get("action_type", "operation")
        answer = (
            f"Action `{action_type}` was rejected by the user. "
            f"No changes were made to the dataset or models."
        )
        return {
            "status": "rejected",
            "answer": answer,
            "data": {"rejected_action": proposed},
        }

    def _node_execute_read_only_analysis(
        self, state: AnalysisAgentState
    ) -> dict[str, Any]:
        session_id = state["session_id"]
        user_id = state.get("user_id")
        question = state.get("question", "")
        active_path = state.get("active_file_path") or ""
        file_type = state.get("file_type") or "csv"
        schema_meta = state.get("schema_metadata") or {}
        followup_ctx = state.get("followup_context") or {}
        route = state.get("route") or QueryRoute.ANALYSIS.value
        max_retries = state.get("max_retries", 2)

        def _load_df_and_meta():
            if active_path and os.path.exists(active_path):
                loaded_df = load_dataframe(active_path, file_type)
                meta = schema_meta or sanitize_schema_metadata(
                    DatasetContextManager._build(loaded_df, active_path)
                )
                return loaded_df, meta
            return None, schema_meta

        loaded, load_retries, load_err = execute_with_bounded_retry(
            "read_only_analysis_load",
            _load_df_and_meta,
            max_retries=max_retries,
        )
        if load_err is not None or loaded is None:
            err_msg = load_err["message"] if load_err else "unknown error"
            return {
                "status": "failed",
                "route": route,
                "answer": f"Unable to read dataset cleanly: {err_msg}",
                "node_errors": [to_python_native(load_err)] if load_err else [],
                "retry_events": to_python_native(load_retries),
                "error": load_err["message"] if load_err else "read_error",
            }

        df, schema_meta = loaded
        q_lower = question.lower().strip()

        # 1. Visualization follow-up ("Visualize the results", "Plot survival by gender", etc.)
        if self._is_visualization_request(q_lower):
            viz_res = self._execute_visualization(
                q_lower, df, schema_meta, followup_ctx
            )
            if viz_res is not None:
                self.memory.record_turn(
                    session_id=session_id,
                    question=question,
                    answer=viz_res["answer"],
                    route=QueryRoute.ANALYSIS.value,
                    resolved_columns=viz_res.get("resolved_columns", []),
                    result_data=viz_res.get("data"),
                    chart_spec=viz_res["charts"][0] if viz_res.get("charts") else None,
                    topic=followup_ctx.get("inherited_topic") or "visualization",
                    user_id=user_id,
                )
                return {
                    "status": "completed",
                    "route": QueryRoute.ANALYSIS.value,
                    "answer": viz_res["answer"],
                    "data": to_python_native(viz_res.get("data")),
                    "charts": to_python_native(viz_res.get("charts", [])),
                    "retry_events": to_python_native(load_retries),
                    "from_cache": False,
                }

        # 2. Analytical rate / grouped follow-up
        # (e.g. "What is the survival rate?" -> "Now compare survival by gender")
        if df is not None:
            analytic_res = self._execute_analytical_followup(
                q_lower, df, schema_meta, followup_ctx
            )
            if analytic_res is not None:
                self.memory.record_turn(
                    session_id=session_id,
                    question=question,
                    answer=analytic_res["answer"],
                    route=QueryRoute.ANALYSIS.value,
                    resolved_columns=analytic_res.get("resolved_columns", []),
                    result_data=analytic_res.get("data"),
                    topic=analytic_res.get("topic"),
                    user_id=user_id,
                )
                return {
                    "status": "completed",
                    "route": QueryRoute.ANALYSIS.value,
                    "answer": analytic_res["answer"],
                    "data": to_python_native(analytic_res.get("data")),
                    "charts": [],
                    "retry_events": to_python_native(load_retries),
                    "from_cache": False,
                }

        # 3. FastQueryEngine deterministic dispatch (metadata/pandas stats)
        if (
            route in (QueryRoute.FAST_QUERY.value, QueryRoute.ANALYSIS.value)
            and schema_meta
        ):
            fast_res = fast_dispatch(question, schema_meta, df)
            is_generic_describe = "Dataset overview:" in fast_res.get("answer", "")
            if not is_generic_describe or route == QueryRoute.FAST_QUERY.value:
                resolved_cols = followup_ctx.get("effective_columns") or []
                self.memory.record_turn(
                    session_id=session_id,
                    question=question,
                    answer=fast_res["answer"],
                    route=QueryRoute.FAST_QUERY.value,
                    resolved_columns=resolved_cols,
                    result_data=fast_res.get("data"),
                    user_id=user_id,
                )
                return {
                    "status": "completed",
                    "route": QueryRoute.FAST_QUERY.value,
                    "answer": fast_res["answer"],
                    "data": to_python_native(fast_res.get("data")),
                    "charts": [],
                    "retry_events": to_python_native(load_retries),
                    "from_cache": False,
                }

        # 4. AI / context-aware fallback (strictly metadata + compact history — NO raw rows)
        answer, ai_retries, ai_err = self._answer_with_ai_or_summary(
            question, state, followup_ctx, max_retries=max_retries
        )
        self.memory.record_turn(
            session_id=session_id,
            question=question,
            answer=answer,
            route=route,
            resolved_columns=followup_ctx.get("effective_columns") or [],
            user_id=user_id,
        )
        return {
            "status": "partial" if ai_err else "completed",
            "route": route,
            "answer": answer,
            "data": followup_ctx.get("last_result_data"),
            "charts": [],
            "node_errors": [to_python_native(ai_err)] if ai_err else [],
            "retry_events": to_python_native(load_retries + ai_retries),
            "error": (ai_err or {}).get("message") if ai_err else None,
            "from_cache": False,
        }

    # ── Edge routers ───────────────────────────────────────────────────────────

    @staticmethod
    def _route_after_plan(
        state: AnalysisAgentState,
    ) -> Literal[
        "safe_fallback",
        "hitl_approval_gate",
        "parallel_analysis",
        "execute_read_only_analysis",
    ]:
        mode = state.get("workflow_mode")
        if mode == "safe_fallback":
            return "safe_fallback"
        if state.get("is_risky") or mode == "hitl_approval_gate":
            return "hitl_approval_gate"
        if mode == "parallel_analysis":
            return "parallel_analysis"
        return "execute_read_only_analysis"

    @staticmethod
    def _route_after_approval(
        state: AnalysisAgentState,
    ) -> Literal["execute_approved_action", "handle_rejection"]:
        if state.get("approval_decision") == "approved":
            return "execute_approved_action"
        return "handle_rejection"

    # ── Analytical & Visualization helpers ─────────────────────────────────────

    @staticmethod
    def _is_visualization_request(q_lower: str) -> bool:
        return bool(
            re.search(
                r"\b(visuali[sz]e|plot|chart|graph|bar\s*chart|histogram|draw)\b",
                q_lower,
            )
        )

    def _execute_analytical_followup(
        self,
        q_lower: str,
        df: pd.DataFrame,
        schema_meta: dict[str, Any],
        followup_ctx: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        if any(
            kw in q_lower for kw in ("age group", "age groups", "age-wise", "age wise")
        ):
            return None

        schema_cols = schema_meta.get("columns", [])
        mentioned = self.memory.match_columns_in_text(q_lower, schema_cols)
        inherited = followup_ctx.get("inherited_columns") or []
        effective = list(dict.fromkeys(mentioned + inherited))
        col_map = {str(c).lower(): str(c) for c in df.columns}

        # Detect grouping column ("by gender", "by sex", "by class", "by <col>")
        group_col: Optional[str] = None
        by_match = re.search(r"\bby\s+([a-zA-Z0-9_]+)", q_lower)
        if by_match:
            token = by_match.group(1).lower()
            matched_group = self.memory.match_columns_in_text(token, schema_cols)
            if matched_group:
                group_col = matched_group[0]
            elif token in col_map:
                group_col = col_map[token]

        # Identify target / metric column
        target_col: Optional[str] = None
        for cand in effective:
            if cand != group_col and cand in df.columns:
                if pd.api.types.is_numeric_dtype(df[cand]):
                    target_col = cand
                    break
        if target_col is None:
            for cand in ["survived", "survival", "target", "outcome", "churn"]:
                if cand in col_map and col_map[cand] != group_col:
                    target_col = col_map[cand]
                    break

        is_survival_q = "surviv" in q_lower or (
            followup_ctx.get("inherited_topic") == "survival" and group_col is not None
        )
        is_rate_q = any(
            w in q_lower
            for w in ("rate", "percentage", "percent", "proportion", "survival")
        )
        is_compare_q = any(
            w in q_lower for w in ("compare", "comparison", "by ", "breakdown", "group")
        )

        # Case A: Grouped comparison (e.g., "Now compare survival by gender")
        if group_col and target_col and (is_compare_q or is_rate_q):
            temp = df[[group_col, target_col]].dropna().copy()
            temp[target_col] = pd.to_numeric(temp[target_col], errors="coerce")
            temp = temp.dropna(subset=[target_col])
            if temp.empty:
                return None

            grouped = (
                temp.groupby(group_col, observed=True)[target_col]
                .agg(mean="mean", count="count")
                .reset_index()
            )
            is_binary = set(temp[target_col].dropna().unique()).issubset(
                {0, 1, 0.0, 1.0}
            )
            metric_label = (
                "survival_rate_pct"
                if (is_survival_q or is_binary)
                else f"mean_{target_col}"
            )

            records: list[dict[str, Any]] = []
            lines: list[str] = []
            for _, row in grouped.iterrows():
                grp_val = str(row[group_col])
                raw_mean = float(row["mean"])
                cnt = int(row["count"])
                if is_survival_q or is_binary:
                    pct = round(raw_mean * 100, 2)
                    records.append(
                        {
                            group_col: grp_val,
                            "rate_pct": pct,
                            "count": cnt,
                        }
                    )
                    lines.append(f"- **{grp_val}**: {pct:.2f}% ({cnt} records)")
                else:
                    val = round(raw_mean, 4)
                    records.append(
                        {
                            group_col: grp_val,
                            "mean": val,
                            "count": cnt,
                        }
                    )
                    lines.append(f"- **{grp_val}**: {val:.4f} ({cnt} records)")

            title_metric = "Survival rate" if is_survival_q else f"{target_col}"
            answer = f"### {title_metric} by `{group_col}`\n\n" + "\n".join(lines)
            return {
                "answer": answer,
                "resolved_columns": [target_col, group_col],
                "topic": "survival" if is_survival_q else target_col.lower(),
                "data": {
                    "analysis": "grouped_comparison",
                    "target_column": target_col,
                    "group_column": group_col,
                    "metric": metric_label,
                    "is_percentage": bool(is_survival_q or is_binary),
                    "groups": records,
                },
            }

        # Case B: Overall rate query (e.g., "What is the survival rate?")
        if target_col and is_rate_q and not group_col:
            series = pd.to_numeric(df[target_col], errors="coerce").dropna()
            if series.empty:
                return None
            rate_pct = round(float(series.mean()) * 100, 2)
            positive_count = int((series == 1).sum())
            total = int(len(series))
            answer = (
                f"The overall `{target_col}` rate is **{rate_pct:.2f}%** "
                f"({positive_count} out of {total} records)."
            )
            return {
                "answer": answer,
                "resolved_columns": [target_col],
                "topic": "survival" if is_survival_q else target_col.lower(),
                "data": {
                    "analysis": "overall_rate",
                    "target_column": target_col,
                    "rate_pct": rate_pct,
                    "positive_count": positive_count,
                    "total_count": total,
                },
            }

        return None

    def _execute_visualization(
        self,
        q_lower: str,
        df: Optional[pd.DataFrame],
        schema_meta: dict[str, Any],
        followup_ctx: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        last_data = followup_ctx.get("last_result_data") or {}

        # Case 1: Visualize prior grouped comparison results (e.g. "Visualize the results")
        if last_data.get("analysis") == "grouped_comparison" and last_data.get(
            "groups"
        ):
            group_col = last_data["group_column"]
            target_col = last_data["target_column"]
            is_pct = last_data.get("is_percentage", False)
            groups = last_data["groups"]
            x_vals = [str(g[group_col]) for g in groups]
            y_key = "rate_pct" if is_pct else "mean"
            y_vals = [g[y_key] for g in groups]
            y_label = f"{target_col} Rate (%)" if is_pct else f"Mean {target_col}"
            title = f"{target_col} by {group_col}"
            chart = {
                "title": title,
                "chart_type": "bar",
                "plotly_json": {
                    "data": [
                        {
                            "type": "bar",
                            "x": x_vals,
                            "y": y_vals,
                            "name": y_label,
                        }
                    ],
                    "layout": {
                        "title": title,
                        "xaxis": {"title": group_col},
                        "yaxis": {"title": y_label},
                    },
                },
            }
            return {
                "answer": (
                    f"Generated bar chart: **{title}** comparing "
                    f"{len(x_vals)} groups ({', '.join(x_vals)})."
                ),
                "resolved_columns": [target_col, group_col],
                "data": {"chart_title": title, "groups": groups},
                "charts": [chart],
            }

        # Case 2: Visualize overall rate from prior turn
        if last_data.get("analysis") == "overall_rate":
            target_col = last_data["target_column"]
            pos = last_data.get("positive_count", 0)
            tot = last_data.get("total_count", 0)
            neg = max(tot - pos, 0)
            title = f"{target_col} Distribution"
            chart = {
                "title": title,
                "chart_type": "bar",
                "plotly_json": {
                    "data": [
                        {
                            "type": "bar",
                            "x": [f"{target_col}=1", f"{target_col}=0"],
                            "y": [pos, neg],
                        }
                    ],
                    "layout": {"title": title, "yaxis": {"title": "Count"}},
                },
            }
            return {
                "answer": (
                    f"Generated distribution chart for `{target_col}` "
                    f"({pos} positive, {neg} negative)."
                ),
                "resolved_columns": [target_col],
                "data": {"chart_title": title},
                "charts": [chart],
            }

        # Case 3: Visualize a mentioned or inherited column directly from df
        if df is not None:
            effective = followup_ctx.get("effective_columns") or []
            col = next((c for c in effective if c in df.columns), None)
            if col is None and len(df.columns) > 0:
                col = str(df.columns[0])
            if col is not None:
                if pd.api.types.is_numeric_dtype(df[col]):
                    vals = df[col].dropna().tolist()[:500]
                    chart = {
                        "title": f"Distribution of {col}",
                        "chart_type": "histogram",
                        "plotly_json": {
                            "data": [{"type": "histogram", "x": vals, "name": col}],
                            "layout": {
                                "title": f"Distribution of {col}",
                                "xaxis": {"title": col},
                            },
                        },
                    }
                else:
                    vc = df[col].astype(str).value_counts().head(15)
                    chart = {
                        "title": f"Counts of {col}",
                        "chart_type": "bar",
                        "plotly_json": {
                            "data": [
                                {
                                    "type": "bar",
                                    "x": vc.index.tolist(),
                                    "y": vc.values.tolist(),
                                }
                            ],
                            "layout": {
                                "title": f"Counts of {col}",
                                "xaxis": {"title": col},
                            },
                        },
                    }
                return {
                    "answer": f"Generated visualization for column `{col}`.",
                    "resolved_columns": [col],
                    "data": {"chart_title": chart["title"]},
                    "charts": [chart],
                }

        return None

    def _answer_with_ai_or_summary(
        self,
        question: str,
        state: AnalysisAgentState,
        followup_ctx: dict[str, Any],
        *,
        max_retries: int = 2,
    ) -> tuple[str, list[dict[str, Any]], Optional[dict[str, Any]]]:
        analysis_ctx = dict(state.get("analysis_context") or {})
        schema_summary = followup_ctx.get("schema_summary") or []
        relevant_schema = followup_ctx.get("relevant_schema_summary") or schema_summary
        recent_turns = followup_ctx.get("recent_turns") or []
        relevant_turns = followup_ctx.get("relevant_turns") or recent_turns

        # Merge compact dataset-aware session memory into AI context (never raw rows)
        enriched_context = {
            **analysis_ctx,
            "relevant_turns": relevant_turns,
            "active_dataset": {
                "dataset_id": followup_ctx.get("active_dataset_id"),
                "version": followup_ctx.get("active_version", 0),
                "rows": followup_ctx.get("row_count"),
                "cols": followup_ctx.get("col_count"),
                "schema": relevant_schema,
                "last_topic": followup_ctx.get("inherited_topic"),
                "last_columns": followup_ctx.get("inherited_columns"),
            },
        }
        history = []
        for turn in recent_turns:
            history.append({"role": "user", "content": turn["question"]})
            history.append({"role": "assistant", "content": turn["answer_summary"]})

        retries: list[dict[str, Any]] = []
        err_record: Optional[dict[str, Any]] = None

        if settings.GROQ_API_KEY:
            from services.ai_service import AIService

            def _call_ai():
                ai = AIService()
                return _run_coro_sync(
                    ai.answer_question(
                        question=question, context=enriched_context, history=history
                    )
                )

            ai_answer, retries, err_record = execute_with_bounded_retry(
                "ai_answer_question",
                _call_ai,
                max_retries=max_retries,
            )
            if ai_answer is not None:
                return ai_answer, retries, None
            logger.warning(
                f"[workflow] AIService fallback triggered after bounded retries: {err_record}"
            )

        col_names = [c["name"] for c in schema_summary if c.get("name")]
        fallback_answer = (
            f"Active dataset `{followup_ctx.get('active_dataset_id')}` "
            f"(v{followup_ctx.get('active_version', 0)}, "
            f"{followup_ctx.get('row_count', 'N/A')} rows × "
            f"{followup_ctx.get('col_count', 'N/A')} cols, "
            f"columns: {', '.join(col_names[:10])}). "
            "Follow-up context resolved for columns: "
            f"{followup_ctx.get('effective_columns') or 'none specified'}."
        )
        return fallback_answer, retries, err_record


# Shared workflow runner singleton
workflow_runner = AnalysisWorkflowRunner()


def run_workflow_turn(
    *,
    session_id: str,
    question: str,
    dataset_id: str = "",
    file_path: str = "",
    file_type: str = "",
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
    schema_metadata: Optional[dict[str, Any]] = None,
    analysis_context: Optional[dict[str, Any]] = None,
    authorized_dataset_ids: Optional[list[str]] = None,
    requested_dataset_version: Optional[Union[int, str]] = None,
    max_retries: int = 2,
    runner: Optional[AnalysisWorkflowRunner] = None,
) -> dict[str, Any]:
    """
    Execute one conversational/analytical turn through the LangGraph workflow.
    Returns a normalized response dict with `status` (`completed`, `partial`,
    `pending_approval`, `rejected`, `abstained`, or `failed`).
    """
    active_runner = runner or workflow_runner
    config = build_thread_config(session_id=session_id, user_id=user_id)
    thread_id = config["configurable"]["thread_id"]
    tctx = active_runner.tracer.new_trace_context()

    with active_runner.tracer.span(
        "request",
        request_id=tctx["request_id"],
        trace_id=tctx["trace_id"],
        session_id=session_id,
        dataset_id=dataset_id or None,
        model="offline_deterministic",
    ) as root_sp:
        initial_state: AnalysisAgentState = {
            "session_id": session_id,
            "thread_id": thread_id,
            "user_id": user_id,
            "request_id": tctx["request_id"],
            "trace_id": tctx["trace_id"],
            "parent_span_id": root_sp.span_id,
            "dataset_id": dataset_id,
            "job_id": job_id,
            "question": question,
            "max_retries": max_retries,
            "active_file_path": file_path,
            "original_file_path": file_path,
            "file_type": file_type,
            "schema_metadata": sanitize_schema_metadata(schema_metadata),
            "analysis_context": analysis_context or {},
            "authorized_dataset_ids": authorized_dataset_ids,
            "requested_dataset_version": requested_dataset_version,
        }

        graph = active_runner.get_graph()
        result = graph.invoke(initial_state, config=config)
        formatted = _format_graph_output(
            result, thread_id=thread_id, session_id=session_id
        )
        root_sp.dataset_version = formatted.get("dataset_version", 0)
        st = formatted.get("status", "completed")
        root_sp.tool_status = (
            st
            if st
            in (
                "partial",
                "failed",
                "pending_approval",
                "rejected",
                "abstained",
            )
            else "ok"
        )
        so = formatted.get("structured_output")
        if isinstance(so, dict):
            root_sp.parse_mode = so.get("parse_mode")
        formatted["request_id"] = tctx["request_id"]
        return formatted


def resume_workflow_turn(
    *,
    thread_id: str,
    decision: str,
    user_id: Optional[str] = None,
    runner: Optional[AnalysisWorkflowRunner] = None,
) -> dict[str, Any]:
    """
    Resume an interrupted LangGraph workflow on the exact `thread_id`
    using `Command(resume=decision)` ('approved' or 'rejected').
    """
    active_runner = runner or workflow_runner
    config = build_thread_config(thread_id=thread_id, user_id=user_id)
    scope = extract_thread_scope(thread_id)
    session_id = scope.get("session_id") or thread_id

    graph = active_runner.get_graph()
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.next:
        raise ValueError(f"No pending interrupt found for thread_id='{thread_id}'")

    normalized = _normalize_decision(decision)
    tctx = active_runner.tracer.new_trace_context()
    with active_runner.tracer.span(
        "request",
        request_id=tctx["request_id"],
        trace_id=tctx["trace_id"],
        session_id=session_id,
        model="offline_deterministic",
    ) as root_sp:
        result = graph.invoke(Command(resume=normalized), config=config)
        formatted = _format_graph_output(
            result, thread_id=thread_id, session_id=session_id
        )
        root_sp.dataset_version = formatted.get("dataset_version", 0)
        st = formatted.get("status", "completed")
        root_sp.tool_status = (
            st
            if st in ("partial", "failed", "pending_approval", "rejected", "abstained")
            else "ok"
        )
        formatted["request_id"] = tctx["request_id"]
        return formatted


def _format_graph_output(
    raw: dict[str, Any],
    thread_id: str,
    session_id: str,
) -> dict[str, Any]:
    interrupts = raw.get("__interrupt__")
    if interrupts:
        first = interrupts[0]
        payload = getattr(first, "value", first)
        proposed_action = (
            payload.get("proposed_action")
            if isinstance(payload, dict)
            else raw.get("proposed_action")
        )
        return {
            "status": "pending_approval",
            "thread_id": thread_id,
            "session_id": session_id,
            "workflow_mode": raw.get("workflow_mode", "hitl_gated"),
            "proposed_action": proposed_action,
            "route": raw.get("route", QueryRoute.ANALYSIS.value),
            "answer": (
                f"Approval required before executing "
                f"`{(proposed_action or {}).get('action_type', 'action')}`: "
                f"{(proposed_action or {}).get('description', '')}"
            ).strip(),
            "dataset_version": raw.get("dataset_version", 0),
            "charts": [],
            "data": None,
            "completed_branches": raw.get("completed_branches") or [],
            "node_errors": raw.get("node_errors") or [],
            "retry_events": raw.get("retry_events") or [],
            "structured_output": None,
            "output_validation_errors": [],
            "error": raw.get("error"),
            "from_cache": False,
        }

    return {
        "status": raw.get("status", "completed"),
        "thread_id": thread_id,
        "session_id": session_id,
        "workflow_mode": raw.get("workflow_mode", "direct_analysis"),
        "proposed_action": raw.get("proposed_action"),
        "route": raw.get("route", QueryRoute.ANALYSIS.value),
        "answer": str(sanitize_secret_and_frame_output(raw.get("answer", "")) or ""),
        "dataset_version": raw.get("dataset_version", 0),
        "charts": raw.get("charts") or [],
        "data": raw.get("data"),
        "completed_branches": raw.get("completed_branches") or [],
        "node_errors": raw.get("node_errors") or [],
        "retry_events": raw.get("retry_events") or [],
        "agent_messages": raw.get("agent_messages") or [],
        "contract_violations": raw.get("contract_violations") or [],
        "conflicts_detected": raw.get("conflicts_detected") or [],
        "coordination_status": raw.get("coordination_status", "complete"),
        "final_report": raw.get("final_report"),
        "structured_output": raw.get("structured_output"),
        "output_validation_errors": raw.get("output_validation_errors") or [],
        "security_violation": raw.get("security_violation"),
        "error": (
            sanitize_error_message(raw["error"])
            if raw.get("error") is not None
            else None
        ),
        "from_cache": raw.get("from_cache", False),
    }
