"""
Query endpoint — routes natural-language questions through the Query Router.

POST /query/{job_id}
  → FAST_QUERY    : answered instantly from cached metadata / Pandas
  → ANALYSIS      : answered by the AI using analysis results as context
  → DEEP_ANALYSIS : answered by the AI using the full pipeline context

All tiers return the same QueryResult schema so the frontend can handle them uniformly.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.orchestration.workflow import resume_workflow_turn, run_workflow_turn
from core.config import settings
from core.database import get_db
from core.dependencies import get_current_user
from core.performance_logger import PerfRecord, PerfTimer, perf_logger
from agents.schemas import QueryRequest, QueryResult, QueryRoute
from models.user import User
from models.analysis import AnalysisJob, AnalysisResult, MLModel, Report
from models.dataset import Dataset
from services.query_router import QueryRouter
from services.fast_query_engine import FastQueryEngine
from services.ai_service import AIService

router = APIRouter()

_router = QueryRouter()
_fast_engine = FastQueryEngine()


class QueryResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["approved", "rejected"]


@router.post("/{job_id}", response_model=QueryResult)
async def query_job(
    job_id: str,
    body: QueryRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Route a question about an analysis job to the appropriate handler.
    Returns a unified QueryResult regardless of which tier handled it.
    """
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])

    # ── Load job ──────────────────────────────────────────────────────────────
    job_result = await db.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
    job = job_result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # ── Determine route ───────────────────────────────────────────────────────
    route = (
        _router.route(body.question)
        if settings.ENABLE_QUERY_ROUTING
        else QueryRoute.ANALYSIS
    )
    session_id = body.session_id or f"job:{job_id}"

    async with PerfTimer() as timer:
        result = await _handle_question(
            question=body.question,
            route=route,
            job_id=job_id,
            dataset_id=str(job.dataset_id),
            session_id=session_id,
            user_id=str(current_user.id),
            db=db,
            timer=timer,
        )

    resolved_route = result.get("route", route)

    perf_logger.record(
        PerfRecord(
            request_id=request_id,
            route=f"POST /query/{job_id}",
            latency_ms=timer.elapsed_ms,
            query_route=resolved_route,
            llm_latency_ms=timer.llm_elapsed_ms if timer.llm_elapsed_ms > 0 else None,
            cache_hit=result.get("from_cache", False),
            job_id=job_id,
            user_id=str(current_user.id),
        )
    )

    return QueryResult(
        answer=result["answer"],
        route=resolved_route,
        from_cache=result.get("from_cache", False),
        requires_pipeline=result.get("requires_pipeline", False),
        latency_ms=round(timer.elapsed_ms, 2),
        llm_latency_ms=(
            round(timer.llm_elapsed_ms, 2) if timer.llm_elapsed_ms > 0 else None
        ),
        data=result.get("data"),
        request_id=request_id,
        status=result.get("status", "completed"),
        thread_id=result.get("thread_id"),
        session_id=result.get("session_id", session_id),
        proposed_action=result.get("proposed_action"),
        dataset_version=result.get("dataset_version", 0),
        charts=result.get("charts") or [],
    )


@router.post("/{job_id}/resume", response_model=QueryResult)
async def resume_query_approval(
    job_id: str,
    body: QueryResumeRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Resume an interrupted query workflow using `Command(resume=decision)`."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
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

    return QueryResult(
        answer=wf_res["answer"],
        route=wf_res.get("route", QueryRoute.ANALYSIS),
        from_cache=False,
        requires_pipeline=False,
        latency_ms=round(timer.elapsed_ms, 2),
        data=wf_res.get("data"),
        request_id=request_id,
        status=wf_res["status"],
        thread_id=wf_res["thread_id"],
        session_id=wf_res["session_id"],
        proposed_action=wf_res.get("proposed_action"),
        dataset_version=wf_res.get("dataset_version", 0),
        charts=wf_res.get("charts") or [],
    )


# ── Internal handlers ──────────────────────────────────────────────────────────


async def _handle_question(
    question: str,
    route: QueryRoute,
    job_id: str,
    dataset_id: str,
    session_id: str,
    user_id: str,
    db: AsyncSession,
    timer: PerfTimer,
) -> dict:
    """Dispatch to the correct handler tier and return a raw result dict."""
    dataset_result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = dataset_result.scalar_one_or_none()

    if (
        settings.ENABLE_LANGGRAPH_WORKFLOW
        and dataset
        and dataset.file_path
        and os.path.exists(dataset.file_path)
    ):
        context_data = await _build_context(
            job_id,
            db,
            deep=route == QueryRoute.DEEP_ANALYSIS,
        )
        return await asyncio.to_thread(
            run_workflow_turn,
            session_id=session_id,
            question=question,
            dataset_id=dataset_id,
            file_path=dataset.file_path,
            file_type=dataset.file_type,
            job_id=job_id,
            user_id=user_id,
            analysis_context=context_data,
        )

    if route in (QueryRoute.FAST_QUERY, QueryRoute.ANALYSIS):
        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            )

        result = await _fast_engine.answer(
            question=question,
            dataset_id=dataset_id,
            job_id=job_id,
            file_path=dataset.file_path,
        )

        if not result.get("requires_pipeline"):
            return result

        # If FastQueryEngine cannot answer the question,
        # continue to the existing AI analysis path.

    # DEEP_ANALYSIS or fallback continues through the existing AI context.
    context_data = await _build_context(
        job_id,
        db,
        deep=route == QueryRoute.DEEP_ANALYSIS,
    )
    timer.start_llm()
    ai = AIService()
    answer = await ai.answer_question(
        question=question,
        context=context_data,
        history=[],
    )
    timer.stop_llm()

    return {"answer": answer, "from_cache": False, "requires_pipeline": False}


async def _build_context(job_id: str, db: AsyncSession, deep: bool) -> dict:
    """
    Build context dict for AI answering.
    deep=True includes ML model results and report; deep=False is lighter.
    """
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
