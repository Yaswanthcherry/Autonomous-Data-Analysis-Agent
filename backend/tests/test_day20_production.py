"""
Day 20 (Track B) Production Deployment & Scaling verification tests:
  1. Health checks (/health, /health/live, /health/ready healthy 200 & degraded 503)
  2. Security headers middleware on responses
  3. SlowAPI rate limiting (429 enforcement without polluting shared state)
  4. PostgreSQL connection pool kwargs & production SECRET_KEY validation
  5. Celery reliability flags & HTTP 503 graceful broker-unavailable fallback
  6. Graceful lifespan shutdown disposing engine & closing Redis cache
  7. Dockerfile non-root/HEALTHCHECK, Nginx /api/ proxy, & Compose YAML checks
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from core.config import Settings, validate_production_config
from core.database import build_engine_kwargs
from main import app, lifespan
from tasks.celery_app import celery_app

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


async def test_health_endpoints_and_security_headers(client):
    r_health = await client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.headers["x-content-type-options"] == "nosniff"
    assert r_health.headers["x-frame-options"] == "DENY"
    assert r_health.headers["referrer-policy"] == "strict-origin-when-cross-origin"

    r_live = await client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "alive"

    # Healthy readiness (mocked Redis ping + real async SQLite SELECT 1)
    mock_redis = MagicMock()
    mock_redis.ping = AsyncMock(return_value=True)
    mock_redis.aclose = AsyncMock(return_value=None)
    with patch("redis.asyncio.from_url", return_value=mock_redis):
        r_ready = await client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"
    assert r_ready.json()["checks"] == {"database": "ok", "redis": "ok"}
    mock_redis.aclose.assert_awaited_once()

    # Degraded readiness -> HTTP 503
    bad_redis = MagicMock()
    bad_redis.ping = AsyncMock(side_effect=ConnectionError("Redis offline"))
    bad_redis.aclose = AsyncMock(return_value=None)
    with patch("redis.asyncio.from_url", return_value=bad_redis):
        r_degraded = await client.get("/health/ready")
    assert r_degraded.status_code == 503
    assert r_degraded.json()["status"] == "not_ready"


async def test_rate_limiting_middleware_enforces_429():
    limited_app = FastAPI()
    test_limiter = Limiter(key_func=get_remote_address, default_limits=["2/minute"])
    limited_app.state.limiter = test_limiter
    limited_app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    limited_app.add_middleware(SlowAPIMiddleware)

    @limited_app.get("/ping")
    async def ping(request: Request):
        return {"ok": True}

    async with AsyncClient(
        transport=ASGITransport(app=limited_app), base_url="http://test"
    ) as ac:
        r1 = await ac.get("/ping")
        r2 = await ac.get("/ping")
        r3 = await ac.get("/ping")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429


def test_postgres_pool_kwargs_and_production_secret_validation():
    pg_kwargs = build_engine_kwargs(
        "postgresql+asyncpg://user:pass@postgres:5432/ai_analyst"
    )
    assert pg_kwargs["pool_pre_ping"] is True
    assert pg_kwargs["pool_size"] >= 1
    assert pg_kwargs["max_overflow"] >= 1
    assert pg_kwargs["pool_timeout"] > 0
    assert pg_kwargs["pool_recycle"] > 0

    sqlite_kwargs = build_engine_kwargs("sqlite+aiosqlite:///./test.db")
    assert "connect_args" in sqlite_kwargs
    assert "poolclass" in sqlite_kwargs

    with pytest.raises(ValueError, match="Unsafe SECRET_KEY"):
        validate_production_config(
            Settings(APP_ENV="production", SECRET_KEY="change-me")
        )

    validate_production_config(
        Settings(
            APP_ENV="production",
            SECRET_KEY="a-very-strong-production-secret-key-value",
        )
    )


def test_celery_reliability_configuration():
    conf = celery_app.conf
    assert conf.broker_connection_retry_on_startup is True
    assert conf.task_acks_late is True
    assert conf.task_reject_on_worker_lost is True
    assert conf.worker_prefetch_multiplier == 1
    assert conf.task_soft_time_limit > 0
    assert conf.task_time_limit >= conf.task_soft_time_limit
    assert conf.worker_max_tasks_per_child == 100


async def test_analysis_start_handles_broker_unavailable_gracefully(client):
    await client.post(
        "/api/v1/auth/register",
        json={
            "email": "day20_broker@example.com",
            "password": "password123",
            "full_name": "Day 20 Tester",
        },
    )
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": "day20_broker@example.com", "password": "password123"},
    )
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    csv_bytes = b"a,b,target\n1,2,0\n3,4,1\n"
    up = await client.post(
        "/api/v1/datasets/upload",
        files={"file": ("day20.csv", io.BytesIO(csv_bytes), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]

    with patch(
        "api.v1.endpoints.analysis.run_analysis_pipeline.delay",
        side_effect=ConnectionError("Redis broker unreachable"),
    ):
        resp = await client.post(
            f"/api/v1/analysis/{dataset_id}/start",
            headers=headers,
        )
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()


async def test_lifespan_graceful_shutdown_closes_cache_and_engine():
    mock_conn = MagicMock()
    mock_conn.run_sync = AsyncMock(return_value=None)
    mock_begin_cm = MagicMock()
    mock_begin_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_begin_cm.__aexit__ = AsyncMock(return_value=None)

    mock_engine = MagicMock()
    mock_engine.begin.return_value = mock_begin_cm
    mock_engine.dispose = AsyncMock(return_value=None)

    with (
        patch("main.cache.close", new=AsyncMock()) as mock_cache_close,
        patch("main.engine", mock_engine),
    ):
        async with lifespan(app):
            pass
    mock_cache_close.assert_awaited_once()
    mock_engine.dispose.assert_awaited_once()


def test_dockerfiles_nginx_and_compose_readiness():
    be_dockerfile = (BACKEND_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in be_dockerfile
    assert "HEALTHCHECK" in be_dockerfile
    assert "/health" in be_dockerfile

    fe_dockerfile = (REPO_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER nextjs" in fe_dockerfile
    assert "HEALTHCHECK" in fe_dockerfile

    nginx_conf = (REPO_ROOT / "nginx" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_pass http://backend;" in nginx_conf
    assert "X-Content-Type-Options" in nginx_conf

    compose_base = yaml.safe_load(
        (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    assert "/health" in " ".join(
        compose_base["services"]["backend"]["healthcheck"]["test"]
    )

    compose_prod = yaml.safe_load(
        (REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )
    assert "postgres" in compose_prod["services"]
    assert "redis" in compose_prod["services"]
    assert "celery_worker" in compose_prod["services"]
    assert "--workers 2" in compose_prod["services"]["backend"]["command"]
