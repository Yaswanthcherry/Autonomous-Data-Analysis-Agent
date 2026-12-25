"""
Read-only LLMOps Observability endpoints (Day 19 — Track B).

Exposes rolling latency percentiles, token/cost totals, tool success rates,
parse_mode breakdown, and sanitized recent trace spans without touching
`/health`, `backend/uploads/`, or `backend/analyst.db`.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query

from app.observability.metrics import compute_llmops_metrics
from app.observability.tracer import analytics_tracer

router = APIRouter()


@router.get("/metrics")
async def get_observability_metrics(
    window_seconds: Optional[float] = Query(default=None, ge=1.0),
    limit: int = Query(default=1000, ge=1, le=5000),
):
    """Return rolling P50/P95/P99 latency, error rate, token/cost, and tool stats."""
    traces = analytics_tracer.read_traces(limit=limit)
    return compute_llmops_metrics(traces, window_seconds=window_seconds)


@router.get("/traces")
async def get_observability_traces(
    limit: int = Query(default=20, ge=1, le=500),
):
    """Return recent sanitized LLMOps span records."""
    traces = analytics_tracer.read_traces(limit=limit)
    return {"count": len(traces), "traces": traces}
