"""
Performance logger — structured per-request performance metrics.

Records:
  - request_id    (from X-Request-ID header set by RequestLoggingMiddleware)
  - route         (endpoint path)
  - query_route   (FAST_QUERY / ANALYSIS / DEEP_ANALYSIS)
  - latency_ms    (total wall time)
  - llm_latency_ms (time spent in LLM calls)
  - cache_hit     (True/False)
  - job_id
  - user_id

Usage:
    async with PerfTimer() as t:
        result = await do_work()
    perf_logger.record(request_id, route, t.elapsed_ms, ...)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


@dataclass
class PerfRecord:
    request_id: str
    route: str
    latency_ms: float
    query_route: Optional[str] = None
    llm_latency_ms: Optional[float] = None
    cache_hit: Optional[bool] = None
    job_id: Optional[str] = None
    user_id: Optional[str] = None
    status_code: int = 200
    extra: dict = field(default_factory=dict)


class PerformanceLogger:
    """Thin wrapper that logs PerfRecords with consistent structure."""

    def record(self, rec: PerfRecord) -> None:
        logger.bind(
            request_id=rec.request_id,
            route=rec.route,
            query_route=rec.query_route,
            latency_ms=round(rec.latency_ms, 2),
            llm_latency_ms=(
                round(rec.llm_latency_ms, 2) if rec.llm_latency_ms is not None else None
            ),
            cache_hit=rec.cache_hit,
            job_id=rec.job_id,
            user_id=rec.user_id,
            status_code=rec.status_code,
            **rec.extra,
        ).info(
            f"[perf] {rec.route} "
            f"route={rec.query_route or '-'} "
            f"latency={rec.latency_ms:.0f}ms "
            + (
                f"llm={rec.llm_latency_ms:.0f}ms "
                if rec.llm_latency_ms is not None
                else ""
            )
            + (
                f"cache={'hit' if rec.cache_hit else 'miss'} "
                if rec.cache_hit is not None
                else ""
            )
            + (f"job={rec.job_id[:8] if rec.job_id else '-'}")
        )


class PerfTimer:
    """Async-safe wall-clock timer (async context manager)."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0
        # Nested LLM timer
        self._llm_start: Optional[float] = None
        self.llm_elapsed_ms: float = 0.0

    async def __aenter__(self) -> "PerfTimer":
        self._start = time.perf_counter()
        return self

    async def __aexit__(self, *_) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000

    def start_llm(self) -> None:
        self._llm_start = time.perf_counter()

    def stop_llm(self) -> None:
        if self._llm_start is not None:
            self.llm_elapsed_ms += (time.perf_counter() - self._llm_start) * 1000
            self._llm_start = None

    def snapshot_ms(self) -> float:
        """Current elapsed without stopping the timer."""
        return (time.perf_counter() - self._start) * 1000


# Module-level singleton
perf_logger = PerformanceLogger()
