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

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
