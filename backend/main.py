"""
AI Data Analyst Agent — FastAPI entry point (Day 20 production hardened).
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.router import api_router
from core.config import settings, validate_production_config
from core.database import Base, engine, get_db
from core.logging import RequestLoggingMiddleware, setup_logging
from services.redis_cache import cache

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_production_config(settings)
    # Create all tables on startup (idempotent — safe in development)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield
    finally:
        try:
            await cache.close()
        except Exception as exc:
            logger.warning(f"[shutdown] Redis cache close warning: {exc}")
        await engine.dispose()
        logger.info("[shutdown] Database engine and cache connections disposed")


limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[settings.RATE_LIMIT_DEFAULT],
    enabled=settings.ENABLE_RATE_LIMITING,
)

app = FastAPI(
    title="AI Data Analyst Agent",
    version="1.0.0",
    description="Autonomous AI-powered data analysis platform",
    docs_url="/docs" if settings.APP_ENV != "production" else None,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "geolocation=(), microphone=(), camera=()"
    )
    return response


app.include_router(api_router, prefix="/api/v1")


@app.get("/health")
@limiter.exempt
async def health(request: Request):
    return {"status": "ok", "version": "1.0.0"}


@app.get("/health/ready")
@limiter.exempt
async def readiness(request: Request, db: AsyncSession = Depends(get_db)):
    """Readiness check - verifies database and Redis connections."""
    redis_client = None
    try:
        await db.execute(text("SELECT 1"))

        import redis.asyncio as redis

        redis_client = redis.from_url(
            settings.REDIS_URL,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        await redis_client.ping()

        return {"status": "ready", "checks": {"database": "ok", "redis": "ok"}}
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error": str(exc)},
        )
    finally:
        if redis_client is not None:
            try:
                await redis_client.aclose()
            except Exception:
                pass


@app.get("/health/live")
@limiter.exempt
async def liveness(request: Request):
    """Liveness check - basic service availability."""
    return {"status": "alive", "timestamp": datetime.now(timezone.utc).isoformat()}
