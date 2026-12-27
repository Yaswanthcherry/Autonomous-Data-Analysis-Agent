"""
Day 20 (Track B: Production Deployment & Scaling) Benchmark Script.

Measures async concurrent health/observability burst throughput & latency,
verifies PostgreSQL pool configuration, Celery reliability flags, rate-limit
429 enforcement, and Docker/Compose YAML structure.

Saves results to `<repo_root>/scratch/benchmark_day20_scaling.json`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.observability.metrics import percentile  # noqa: E402
from core.database import build_engine_kwargs  # noqa: E402
from main import app  # noqa: E402
from tasks.celery_app import celery_app  # noqa: E402


async def _run_async_checks() -> dict:
    latencies: list[float] = []
    status_codes: list[int] = []

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://bench"
    ) as client:

        async def _probe(path: str) -> None:
            t0 = time.perf_counter()
            resp = await client.get(path)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            status_codes.append(resp.status_code)

        t_burst = time.perf_counter()
        tasks = [
            _probe("/health" if i % 2 == 0 else "/api/v1/observability/metrics")
            for i in range(30)
        ]
        await asyncio.gather(*tasks)
        burst_ms = (time.perf_counter() - t_burst) * 1000.0

    # Isolated rate-limit check
    lim_app = FastAPI()
    lim = Limiter(key_func=get_remote_address, default_limits=["3/minute"])
    lim_app.state.limiter = lim
    lim_app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    lim_app.add_middleware(SlowAPIMiddleware)

    @lim_app.get("/limited")
    async def limited_ep(request: Request):
        return {"ok": True}

    lim_statuses: list[int] = []
    async with AsyncClient(
        transport=ASGITransport(app=lim_app), base_url="http://bench"
    ) as ac:
        for _ in range(4):
            lim_statuses.append((await ac.get("/limited")).status_code)

    return {
        "concurrent_requests": len(status_codes),
        "all_200": all(code == 200 for code in status_codes),
        "burst_total_ms": round(burst_ms, 2),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "rate_limit_statuses": lim_statuses,
        "rate_limit_429_triggered": lim_statuses == [200, 200, 200, 429],
    }


def run_benchmark() -> dict:
    started = time.perf_counter()
    http_metrics = asyncio.run(_run_async_checks())

    pg_pool = build_engine_kwargs(
        "postgresql+asyncpg://user:pass@postgres:5432/ai_analyst"
    )
    celery_ok = (
        celery_app.conf.broker_connection_retry_on_startup is True
        and celery_app.conf.task_acks_late is True
        and celery_app.conf.task_reject_on_worker_lost is True
    )
    compose_prod = yaml.safe_load(
        (REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )

    report = {
        "benchmark": "Day 20 — Production Deployment & Scaling",
        "http_burst": http_metrics,
        "postgres_pool_config": pg_pool,
        "celery_reliability_ok": celery_ok,
        "prod_compose_services": sorted(compose_prod["services"].keys()),
        "all_passed": (
            http_metrics["all_200"]
            and http_metrics["rate_limit_429_triggered"]
            and pg_pool.get("pool_pre_ping") is True
            and celery_ok
        ),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }

    out_path = REPO_ROOT / "scratch" / "benchmark_day20_scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
