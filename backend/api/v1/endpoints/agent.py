"""
Agent orchestration & HITL resume endpoints.

Provides session-scoped multi-turn dataset queries (`POST /agent/query`),
interrupt approval/rejection (`POST /agent/resume`), and session memory inspection
(`GET /agent/session/{session_id}`).
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.analysis_memory import analysis_memory
from app.orchestration.workflow import resume_workflow_turn, run_workflow_turn
from core.database import get_db
from core.dependencies import get_current_user
from models.dataset import Dataset
from models.user import User

router = APIRouter()


class AgentQueryRequest(BaseModel):
    session_id: str
    question: str
    dataset_id: Optional[str] = None
    max_retries: int = 2


class AgentResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["approved", "rejected"]


class AgentTurnResponse(BaseModel):
    status: str
    thread_id: str
    session_id: str
    route: str
    answer: str
    workflow_mode: Optional[str] = None
    coordination_status: str = "complete"
    proposed_action: Optional[dict[str, Any]] = None
    dataset_version: int = 0
    charts: list[dict[str, Any]] = Field(default_factory=list)
    data: Optional[dict[str, Any]] = None
    final_report: Optional[dict[str, Any]] = None
    structured_output: Optional[dict[str, Any]] = None
    output_validation_errors: list[dict[str, Any]] = Field(default_factory=list)
    agent_messages: list[dict[str, Any]] = Field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    contract_violations: list[dict[str, Any]] = Field(default_factory=list)
    completed_branches: list[str] = Field(default_factory=list)
    node_errors: list[dict[str, Any]] = Field(default_factory=list)
    retry_events: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


@router.post("/query", response_model=AgentTurnResponse)
async def agent_query(
    body: AgentQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Execute an analytical turn via LangGraph with session memory & HITL gating."""
    dataset_id = body.dataset_id
    file_path = ""
    file_type = ""

    if dataset_id:
        res = await db.execute(
            select(Dataset).where(
                Dataset.id == dataset_id,
                Dataset.owner_id == current_user.id,
            )
        )
        dataset = res.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        file_path = dataset.file_path
        file_type = dataset.file_type
    else:
        try:
            existing = analysis_memory.get(
                body.session_id, user_id=str(current_user.id)
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        if not existing or not existing.active_dataset_id:
            raise HTTPException(
                status_code=400,
                detail="No active dataset in this session. Provide dataset_id on the first turn.",
            )
        dataset_id = existing.active_dataset_id
        file_path = existing.active_file_path or ""

    try:
        result = await asyncio.to_thread(
            run_workflow_turn,
            session_id=body.session_id,
            question=body.question,
            dataset_id=dataset_id,
            file_path=file_path,
            file_type=file_type,
            user_id=str(current_user.id),
            max_retries=body.max_retries,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return AgentTurnResponse(
        status=result["status"],
        thread_id=result["thread_id"],
        session_id=result["session_id"],
        route=result["route"],
        answer=result["answer"],
        workflow_mode=result.get("workflow_mode"),
        coordination_status=result.get("coordination_status", "complete"),
        proposed_action=result.get("proposed_action"),
        dataset_version=result.get("dataset_version", 0),
        charts=result.get("charts") or [],
        data=result.get("data"),
        final_report=result.get("final_report"),
        structured_output=result.get("structured_output"),
        output_validation_errors=result.get("output_validation_errors") or [],
        agent_messages=result.get("agent_messages") or [],
        conflicts_detected=result.get("conflicts_detected") or [],
        contract_violations=result.get("contract_violations") or [],
        completed_branches=result.get("completed_branches") or [],
        node_errors=result.get("node_errors") or [],
        retry_events=result.get("retry_events") or [],
        error=result.get("error"),
    )


@router.post("/resume", response_model=AgentTurnResponse)
async def agent_resume(
    body: AgentResumeRequest,
    current_user: User = Depends(get_current_user),
):
    """Resume an interrupted LangGraph workflow using `Command(resume=decision)`."""
    try:
        result = await asyncio.to_thread(
            resume_workflow_turn,
            thread_id=body.thread_id,
            decision=body.decision,
            user_id=str(current_user.id),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return AgentTurnResponse(
        status=result["status"],
        thread_id=result["thread_id"],
        session_id=result["session_id"],
        route=result["route"],
        answer=result["answer"],
        workflow_mode=result.get("workflow_mode"),
        coordination_status=result.get("coordination_status", "complete"),
        proposed_action=result.get("proposed_action"),
        dataset_version=result.get("dataset_version", 0),
        charts=result.get("charts") or [],
        data=result.get("data"),
        final_report=result.get("final_report"),
        structured_output=result.get("structured_output"),
        output_validation_errors=result.get("output_validation_errors") or [],
        agent_messages=result.get("agent_messages") or [],
        conflicts_detected=result.get("conflicts_detected") or [],
        contract_violations=result.get("contract_violations") or [],
        completed_branches=result.get("completed_branches") or [],
        node_errors=result.get("node_errors") or [],
        retry_events=result.get("retry_events") or [],
        error=result.get("error"),
    )


@router.get("/session/{session_id}")
async def get_session_memory(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    """Inspect sanitized session memory (schema + turn summaries, no raw rows)."""
    try:
        state = analysis_memory.get(session_id, user_id=str(current_user.id))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")
    return state.model_dump()
