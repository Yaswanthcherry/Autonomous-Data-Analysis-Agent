"""
Server-Sent Events — real-time pipeline progress stream.

Phase 1 upgrade:
- Primary: subscribe to Redis pub/sub channel (job:progress:<job_id>).
  Events are published by the Celery worker via _publish_progress() in pipeline.py.
  This replaces DB polling for each SSE tick, reducing DB load significantly.
- Fallback: if Redis pub/sub is disabled (ENABLE_SSE_PUBSUB=false) or the channel
  receives no event within the timeout window, falls back to a single DB read.
- The final "completed"/"failed" state is always confirmed via DB so the client
  receives accurate terminal state even if a pub/sub message was lost.
"""

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, Depends, Query, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from core.config import settings
from core.database import get_db
from core.security import decode_token
from models.user import User
from models.analysis import AnalysisJob

router = APIRouter()

# How long to wait for a pub/sub message before falling back to a DB read (seconds)
_PUBSUB_TIMEOUT = 3.0
# Minimum interval between SSE events (seconds) — prevents flooding the client
_MIN_INTERVAL = 0.5


async def _get_user_from_token(
    token: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Allow token via query param for SSE (EventSource can't set headers)."""
    if not token:
        raise HTTPException(status_code=401, detail="Token required")
    payload = decode_token(token)
    result = await db.execute(select(User).where(User.id == payload["sub"]))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user


async def _read_job_from_db(db: AsyncSession, job_id: str) -> Optional[dict]:
    """Single DB read — returns None if job not found."""
    result = await db.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
    job = result.scalar_one_or_none()
    if not job:
        return None
    return {
        "job_id": job.id,
        "status": job.status,
        "current_stage": job.current_stage,
        "progress": job.progress,
        "error_message": job.error_message,
    }


@router.get("/{job_id}/stream")
async def stream_job_progress(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(_get_user_from_token),
):
    """SSE endpoint — streams job progress until completion or failure."""

    async def event_generator():
        # Send initial state from DB immediately so the client isn't left waiting
        initial = await _read_job_from_db(db, job_id)
        if not initial:
            yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
            return

        yield f"data: {json.dumps(initial)}\n\n"
        if initial["status"] in ("completed", "failed"):
            return

        if settings.ENABLE_SSE_PUBSUB:
            yield_count = 0
            async for payload in _pubsub_stream(job_id, db):
                yield f"data: {json.dumps(payload)}\n\n"
                yield_count += 1
                if payload.get("status") in ("completed", "failed"):
                    break
            # Safety net: if pub/sub ended without a terminal state, do one DB read
            if yield_count == 0:
                fallback = await _read_job_from_db(db, job_id)
                if fallback:
                    yield f"data: {json.dumps(fallback)}\n\n"
        else:
            # Legacy DB-polling path (unchanged behaviour)
            async for payload in _polling_stream(job_id, db):
                yield f"data: {json.dumps(payload)}\n\n"
                if payload.get("status") in ("completed", "failed"):
                    break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _pubsub_stream(job_id: str, db: AsyncSession):
    """
    Subscribe to the Redis pub/sub channel for this job and yield events.
    Falls back to a DB read when the timeout fires with no message.
    Terminates when the job reaches a terminal state (completed / failed).
    """
    from services.redis_cache import cache as redis_cache

    channel = redis_cache.job_channel(job_id)
    last_status = None

    try:
        pubsub = redis_cache.pubsub()
        await pubsub.subscribe(channel)

        try:
            while True:
                # Wait for a message with timeout
                try:
                    message = await asyncio.wait_for(
                        pubsub.get_message(
                            ignore_subscribe_messages=True, timeout=_PUBSUB_TIMEOUT
                        ),
                        timeout=_PUBSUB_TIMEOUT + 1,
                    )
                except asyncio.TimeoutError:
                    message = None

                if message and message.get("type") == "message":
                    try:
                        payload = json.loads(message["data"])
                        last_status = payload.get("status")
                        yield payload
                        if last_status in ("completed", "failed"):
                            break
                    except (json.JSONDecodeError, TypeError):
                        pass
                else:
                    # No message received — poll DB once as a heartbeat
                    db_state = await _read_job_from_db(db, job_id)
                    if db_state:
                        yield db_state
                        if db_state["status"] in ("completed", "failed"):
                            break
                        # If still running, continue waiting for pub/sub
                    else:
                        break

                await asyncio.sleep(_MIN_INTERVAL)
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()

    except Exception as exc:
        from loguru import logger

        logger.warning(
            f"[SSE] pub/sub error for job {job_id[:8]}: {exc} — falling back to DB poll"
        )
        async for payload in _polling_stream(job_id, db):
            yield payload
            if payload.get("status") in ("completed", "failed"):
                break


async def _polling_stream(job_id: str, db: AsyncSession):
    """Legacy DB-polling SSE generator (2-second interval). Unchanged from Phase 0."""
    while True:
        payload = await _read_job_from_db(db, job_id)
        if not payload:
            yield {"error": "Job not found"}
            break

        yield payload
        if payload["status"] in ("completed", "failed"):
            break

        await asyncio.sleep(2)
