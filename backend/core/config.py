from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    APP_ENV: str = "development"
    SECRET_KEY: str = "change-me"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    DATABASE_URL: str = "sqlite+aiosqlite:////app/data/analyst.db"
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://redis:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/1"
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE_MB: int = 100

    CORS_ORIGINS: List[str] = [
        "http://localhost",
        "http://localhost:3000",
        "http://127.0.0.1",
        "http://127.0.0.1:3000",
    ]

    # ── Phase 1: Performance & caching ────────────────────────────────────────
    # TTL (seconds) for cached dataset metadata and query results in Redis.
    REDIS_CACHE_TTL: int = 3600  # 1 hour for dataset metadata
    REDIS_QUERY_CACHE_TTL: int = 600  # 10 minutes for repeated query results

    # Feature flags — set to False in .env to disable without code changes
    ENABLE_QUERY_ROUTING: bool = True  # Route chat queries through Fast/Analysis/Deep
    ENABLE_REDIS_CACHE: bool = True  # Cache dataset metadata + query results
    ENABLE_PARALLEL_PIPELINE: bool = True  # Run charts + initial insights in parallel
    ENABLE_SSE_PUBSUB: bool = True  # Use Redis pub/sub instead of DB polling for SSE

    # ── Day 12: LangGraph orchestration & checkpointing ───────────────────────
    CHECKPOINTER_BACKEND: str = (
        "memory"  # "memory" (local dev) | "postgres" (production)
    )
    CHECKPOINTER_POSTGRES_URI: str = ""  # Optional Postgres DSN for PostgresSaver
    ENABLE_LANGGRAPH_WORKFLOW: bool = True

    # ── Day 20: Production scaling, pooling, rate limiting & worker safety ────
    ENABLE_RATE_LIMITING: bool = True
    RATE_LIMIT_DEFAULT: str = "120/minute"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_POOL_TIMEOUT: int = 30
    DB_POOL_RECYCLE: int = 1800
    CELERY_TASK_SOFT_TIME_LIMIT: int = 600
    CELERY_TASK_TIME_LIMIT: int = 660

    model_config = {"env_file": ".env", "extra": "ignore"}


def validate_production_config(cfg: Settings) -> None:
    """Fail fast in production when unsafe default secrets are configured."""
    if (cfg.APP_ENV or "").strip().lower() == "production":
        secret = (cfg.SECRET_KEY or "").strip()
        if not secret or secret == "change-me" or len(secret) < 16:
            raise ValueError(
                "Unsafe SECRET_KEY in production: set a strong SECRET_KEY (>=16 chars)."
            )


settings = Settings()
