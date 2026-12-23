"""
Chat endpoint — conversational Q&A about an analysis job.

Phase 1 upgrade:
- Routes each message through the Query Router.
- FAST_QUERY messages are answered by FastQueryEngine (no LLM, <100 ms).
- ANALYSIS and DEEP_ANALYSIS still use AIService but with appropriately scoped context.
- All responses include route, latency_ms, and from_cache metadata.
- Performance metrics are recorded via perf_logger.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel, Field

from app.orchestration.workflow import resume_workflow_turn, run_workflow_turn
from core.config import settings
from core.database import get_db
from core.dependencies import get_current_user
from core.performance_logger import PerfRecord, PerfTimer, perf_logger
from agents.schemas import QueryRoute
from models.user import User
from models.analysis import AnalysisJob, ChatMessage, AnalysisResult, MLModel, Report
from models.dataset import Dataset
from services.ai_service import AIService
from services.query_router import QueryRouter
from services.fast_query_engine import FastQueryEngine

import uuid as _uuid

router = APIRouter()

_query_router = QueryRouter()
_fast_engine = FastQueryEngine()


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["approved", "rejected"]
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    role: str = "assistant"
    content: str
    route: str = QueryRoute.ANALYSIS
    from_cache: bool = False
    latency_ms: float = 0.0
    llm_latency_ms: float | None = None
    status: str = "completed"
    coordination_status: str = "complete"
    thread_id: Optional[str] = None
    session_id: Optional[str] = None
    proposed_action: Optional[dict[str, Any]] = None
    dataset_version: int = 0
    charts: list[dict[str, Any]] = Field(default_factory=list)
    data: Optional[dict[str, Any]] = None
    agent_messages: list[dict[str, Any]] = Field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    contract_violations: list[dict[str, Any]] = Field(default_factory=list)
    final_report: Optional[dict[str, Any]] = None
    structured_output: Optional[dict[str, Any]] = None
    output_validation_errors: list[dict[str, Any]] = Field(default_factory=list)


@router.post("/{job_id}/message", response_model=ChatResponse)
async def send_message(
    job_id: str,
    body: ChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    request_id = request.headers.get("X-Request-ID", str(_uuid.uuid4())[:8])

    job_result = await db.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
    job = job_result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # ── Route the question ────────────────────────────────────────────────────
    route = (
        _query_router.route(body.message)
        if settings.ENABLE_QUERY_ROUTING
        else QueryRoute.ANALYSIS
    )

    from_cache = False
    llm_ms: float | None = None
    session_id = body.session_id or f"job:{job_id}"
    status = "completed"
    coordination_status = "complete"
    thread_id: Optional[str] = None
    proposed_action: Optional[dict[str, Any]] = None
    dataset_version = 0
    charts: list[dict[str, Any]] = []
    extra_data: Optional[dict[str, Any]] = None
    agent_messages: list[dict[str, Any]] = []
    conflicts_detected: list[dict[str, Any]] = []
    contract_violations: list[dict[str, Any]] = []
    final_report: Optional[dict[str, Any]] = None
    structured_output: Optional[dict[str, Any]] = None
    output_validation_errors: list[dict[str, Any]] = []

    async with PerfTimer() as timer:
        dataset_id = str(job.dataset_id)
        dataset_result = await db.execute(
            select(Dataset).where(Dataset.id == job.dataset_id)
        )
        dataset = dataset_result.scalar_one_or_none()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            )

        if (
            settings.ENABLE_LANGGRAPH_WORKFLOW
            and dataset.file_path
            and os.path.exists(dataset.file_path)
        ):
            analysis_ctx = await _build_db_context(
                job_id, db, deep=(route == QueryRoute.DEEP_ANALYSIS)
            )
            wf_res = await asyncio.to_thread(
                run_workflow_turn,
                session_id=session_id,
                question=body.message,
                dataset_id=dataset_id,
                file_path=dataset.file_path,
                file_type=dataset.file_type,
                job_id=job_id,
                user_id=str(current_user.id),
                analysis_context=analysis_ctx,
            )
            status = wf_res["status"]
            coordination_status = wf_res.get("coordination_status", "complete")
            thread_id = wf_res["thread_id"]
            proposed_action = wf_res.get("proposed_action")
            dataset_version = wf_res.get("dataset_version", 0)
            charts = wf_res.get("charts") or []
            extra_data = wf_res.get("data")
            agent_messages = wf_res.get("agent_messages") or []
            conflicts_detected = wf_res.get("conflicts_detected") or []
            contract_violations = wf_res.get("contract_violations") or []
            final_report = wf_res.get("final_report")
            structured_output = wf_res.get("structured_output")
            output_validation_errors = wf_res.get("output_validation_errors") or []
            route = wf_res.get("route", route)
            answer = wf_res["answer"]
            from_cache = wf_res.get("from_cache", False)
        elif route in (QueryRoute.FAST_QUERY, QueryRoute.ANALYSIS):
            fast_result = await _fast_engine.answer(
                question=body.message,
                dataset_id=dataset_id,
                job_id=job_id,
                file_path=dataset.file_path,
            )
            if not fast_result.get("requires_pipeline"):
                answer = fast_result["answer"]
                from_cache = fast_result.get("from_cache", False)
            else:
                # Metadata not cached yet — fall through to AI
                route = QueryRoute.ANALYSIS
                answer = await _ai_answer(job_id, body.message, route, db, timer)
                llm_ms = timer.llm_elapsed_ms if timer.llm_elapsed_ms > 0 else None
        else:
            answer = await _ai_answer(job_id, body.message, route, db, timer)
            llm_ms = timer.llm_elapsed_ms if timer.llm_elapsed_ms > 0 else None

    # ── Persist messages (skip final assistant answer while awaiting HITL) ─────
    if status != "pending_approval":
        user_msg = ChatMessage(
            id=str(_uuid.uuid4()), job_id=job_id, role="user", content=body.message
        )
        assistant_msg = ChatMessage(
            id=str(_uuid.uuid4()), job_id=job_id, role="assistant", content=answer
        )
        db.add(user_msg)
        db.add(assistant_msg)
        await db.commit()
    else:
        user_msg = ChatMessage(
            id=str(_uuid.uuid4()), job_id=job_id, role="user", content=body.message
        )
        db.add(user_msg)
        await db.commit()

    perf_logger.record(
        PerfRecord(
            request_id=request_id,
            route=f"POST /chat/{job_id}/message",
            latency_ms=timer.elapsed_ms,
            query_route=route,
            llm_latency_ms=llm_ms,
            cache_hit=from_cache,
            job_id=job_id,
            user_id=str(current_user.id),
        )
    )

    return ChatResponse(
        role="assistant",
        content=answer,
        route=route,
        from_cache=from_cache,
        latency_ms=round(timer.elapsed_ms, 2),
        llm_latency_ms=round(llm_ms, 2) if llm_ms is not None else None,
        status=status,
        coordination_status=coordination_status,
        thread_id=thread_id,
        session_id=session_id,
        proposed_action=proposed_action,
        dataset_version=dataset_version,
        charts=charts,
        data=extra_data,
        agent_messages=agent_messages,
        conflicts_detected=conflicts_detected,
        contract_violations=contract_violations,
        final_report=final_report,
        structured_output=structured_output,
        output_validation_errors=output_validation_errors,
    )


@router.post("/{job_id}/resume", response_model=ChatResponse)
async def resume_chat_approval(
    job_id: str,
    body: ChatResumeRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Resume an interrupted chat workflow with 'approved' or 'rejected'."""
    job_result = await db.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
    job = job_result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async with PerfTimer() as timer:
        try:
            wf_res = await asyncio.to_thread(
                resume_workflow_turn,
                thread_id=body.thread_id,
                decision=body.decision,
                user_id=str(current_user.id),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    assistant_msg = ChatMessage(
        id=str(_uuid.uuid4()),
        job_id=job_id,
        role="assistant",
        content=wf_res["answer"],
    )
    db.add(assistant_msg)
    await db.commit()

    return ChatResponse(
        role="assistant",
        content=wf_res["answer"],
        route=wf_res.get("route", QueryRoute.ANALYSIS),
        from_cache=False,
        latency_ms=round(timer.elapsed_ms, 2),
        status=wf_res["status"],
        coordination_status=wf_res.get("coordination_status", "complete"),
        thread_id=wf_res["thread_id"],
        session_id=wf_res["session_id"],
        proposed_action=wf_res.get("proposed_action"),
        dataset_version=wf_res.get("dataset_version", 0),
        charts=wf_res.get("charts") or [],
        data=wf_res.get("data"),
        agent_messages=wf_res.get("agent_messages") or [],
        conflicts_detected=wf_res.get("conflicts_detected") or [],
        contract_violations=wf_res.get("contract_violations") or [],
        final_report=wf_res.get("final_report"),
        structured_output=wf_res.get("structured_output"),
        output_validation_errors=wf_res.get("output_validation_errors") or [],
    )


@router.get("/{job_id}/history")
async def get_history(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.job_id == job_id)
        .order_by(ChatMessage.created_at.asc())
    )
    messages = result.scalars().all()
    return [
        {"role": m.role, "content": m.content, "created_at": m.created_at}
        for m in messages
    ]


# ── Helpers ────────────────────────────────────────────────────────────────────


async def _build_db_context(
    job_id: str,
    db: AsyncSession,
    deep: bool,
) -> dict[str, Any]:
    """Build lightweight analysis results/model context for the workflow."""
    results_q = await db.execute(
        select(AnalysisResult).where(AnalysisResult.job_id == job_id)
    )
    results = results_q.scalars().all()

    models_list: list = []
    report = None

    if deep:
        models_q = await db.execute(select(MLModel).where(MLModel.job_id == job_id))
        models_list = models_q.scalars().all()
        report_q = await db.execute(select(Report).where(Report.job_id == job_id))
        report = report_q.scalar_one_or_none()

    return {
        "results": [{"type": r.result_type, "data": r.data} for r in results],
        "models": [
            {"name": m.model_name, "metrics": m.metrics, "is_best": m.is_best}
            for m in models_list
        ],
        "summary": report.executive_summary if report else None,
        "insights": report.business_insights if report else None,
    }


async def _ai_answer(
    job_id: str,
    question: str,
    route: QueryRoute,
    db: AsyncSession,
    timer: PerfTimer,
) -> str:
    """Call AIService with context appropriate for the route tier."""
    deep = route == QueryRoute.DEEP_ANALYSIS
    context_data = await _build_db_context(job_id, db, deep=deep)

    # Last 20 messages for context
    history_q = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.job_id == job_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(20)
    )
    history = history_q.scalars().all()

    ai = AIService()
    timer.start_llm()
    answer = await ai.answer_question(
        question=question,
        context=context_data,
        history=[{"role": m.role, "content": m.content} for m in history],
    )
    timer.stop_llm()
    return answer
