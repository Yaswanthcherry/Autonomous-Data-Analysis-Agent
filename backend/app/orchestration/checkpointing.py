"""
LangGraph Checkpointing Foundation.

Provides a reusable checkpointer factory using `MemorySaver` for local development
and a clean production hook for `PostgresSaver` (via `langgraph-checkpoint-postgres`).
Enforces strict `thread_id` scoping per `session_id` (and optional `user_id`)
to prevent cross-session memory leakage.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger

from core.config import settings


def _normalize_postgres_dsn(dsn: str) -> str:
    """Convert SQLAlchemy asyncpg/psycopg2 DSNs into a standard libpq/psycopg URI."""
    cleaned = dsn.strip()
    for prefix in (
        "postgresql+asyncpg://",
        "postgresql+psycopg2://",
        "postgresql+psycopg://",
    ):
        if cleaned.startswith(prefix):
            return "postgresql://" + cleaned[len(prefix) :]
    return cleaned


def _create_postgres_saver(postgres_uri: str) -> BaseCheckpointSaver:
    """
    Instantiate a production PostgresSaver.

    Requires `langgraph-checkpoint-postgres` and `psycopg` in production.
    Kept isolated so local development works with zero Postgres dependencies.
    """
    if not postgres_uri or not postgres_uri.strip():
        raise ValueError(
            "CHECKPOINTER_POSTGRES_URI (or a PostgreSQL DATABASE_URL) is required "
            "when CHECKPOINTER_BACKEND='postgres'."
        )

    try:
        from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PostgresSaver requested but 'langgraph-checkpoint-postgres' is not installed. "
            "Install it with: pip install langgraph-checkpoint-postgres psycopg[binary]"
        ) from exc

    dsn = _normalize_postgres_dsn(postgres_uri)
    saver = PostgresSaver.from_conn_string(dsn)
    if hasattr(saver, "setup"):
        saver.setup()
    logger.info("[checkpointing] Initialized PostgresSaver for production persistence")
    return saver


def create_checkpointer(
    backend: Optional[str] = None,
    postgres_uri: Optional[str] = None,
) -> BaseCheckpointSaver:
    """
    Build a LangGraph checkpointer instance.

    Args:
        backend: "memory" (default local dev) or "postgres" (production).
        postgres_uri: Optional PostgreSQL connection string when using "postgres".
    """
    chosen_backend = (
        (
            backend
            or os.getenv("CHECKPOINTER_BACKEND")
            or getattr(settings, "CHECKPOINTER_BACKEND", "memory")
        )
        .strip()
        .lower()
    )

    if chosen_backend == "memory":
        logger.debug("[checkpointing] Using MemorySaver for local checkpointing")
        return MemorySaver()

    if chosen_backend == "postgres":
        if postgres_uri is not None:
            dsn = postgres_uri
        else:
            dsn = os.getenv("CHECKPOINTER_POSTGRES_URI") or getattr(
                settings, "CHECKPOINTER_POSTGRES_URI", ""
            )
            if not dsn and settings.DATABASE_URL.startswith("postgresql"):
                dsn = settings.DATABASE_URL
        return _create_postgres_saver(dsn)

    raise ValueError(f"Unsupported checkpointer backend: '{chosen_backend}'")


class CheckpointerRegistry:
    """Thread-safe singleton holder for the active LangGraph checkpointer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checkpointer: Optional[BaseCheckpointSaver] = None
        self._backend: Optional[str] = None

    def get(
        self,
        backend: Optional[str] = None,
        postgres_uri: Optional[str] = None,
    ) -> BaseCheckpointSaver:
        with self._lock:
            target_backend = (
                (
                    backend
                    or os.getenv("CHECKPOINTER_BACKEND")
                    or getattr(settings, "CHECKPOINTER_BACKEND", "memory")
                )
                .strip()
                .lower()
            )
            if self._checkpointer is None or (
                backend is not None and self._backend != target_backend
            ):
                self._checkpointer = create_checkpointer(
                    backend=target_backend,
                    postgres_uri=postgres_uri,
                )
                self._backend = target_backend
            return self._checkpointer

    def reset(self) -> None:
        """Reset the cached checkpointer (primarily for isolated tests)."""
        with self._lock:
            self._checkpointer = None
            self._backend = None


_registry = CheckpointerRegistry()


def get_checkpointer(
    backend: Optional[str] = None,
    postgres_uri: Optional[str] = None,
) -> BaseCheckpointSaver:
    """Return the shared LangGraph checkpointer instance."""
    return _registry.get(backend=backend, postgres_uri=postgres_uri)


def reset_checkpointer() -> None:
    """Clear the shared checkpointer instance (used in test isolation)."""
    _registry.reset()


def build_thread_id(session_id: str, user_id: Optional[str] = None) -> str:
    """
    Construct a strict, deterministic `thread_id` scoped to `session_id`
    (and `user_id` when available) to prevent cross-session memory leakage.
    """
    if not session_id or not str(session_id).strip():
        raise ValueError(
            "A non-empty session_id is required to scope LangGraph thread_id"
        )

    clean_session = str(session_id).strip()
    if any(ch in clean_session for ch in ("\n", "\r", "\x00")):
        raise ValueError("session_id contains invalid control characters")

    if user_id is not None and str(user_id).strip():
        clean_user = str(user_id).strip()
        if any(ch in clean_user for ch in ("\n", "\r", "\x00")):
            raise ValueError("user_id contains invalid control characters")
        return f"user:{clean_user}:session:{clean_session}"

    return f"session:{clean_session}"


def extract_thread_scope(thread_id: str) -> dict[str, Optional[str]]:
    """Parse user_id and session_id from a scoped thread_id."""
    if not thread_id or not str(thread_id).strip():
        raise ValueError("thread_id must be a non-empty string")

    tid = str(thread_id).strip()
    if tid.startswith("user:") and ":session:" in tid:
        remainder = tid[len("user:") :]
        user_part, session_part = remainder.split(":session:", 1)
        return {"user_id": user_part or None, "session_id": session_part or None}
    if tid.startswith("session:"):
        return {"user_id": None, "session_id": tid[len("session:") :] or None}
    return {"user_id": None, "session_id": tid}


def validate_thread_ownership(thread_id: str, user_id: Optional[str] = None) -> None:
    """
    Ensure a caller cannot resume or inspect a thread scoped to another user.
    """
    scope = extract_thread_scope(thread_id)
    owner = scope.get("user_id")
    if owner is not None and user_id is not None and str(owner) != str(user_id):
        raise PermissionError(
            f"Thread '{thread_id}' is scoped to a different user and cannot be accessed"
        )


def build_thread_config(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build the LangGraph RunnableConfig dict with a strict `configurable.thread_id`.
    """
    if thread_id is not None and str(thread_id).strip():
        resolved = str(thread_id).strip()
        validate_thread_ownership(resolved, user_id=user_id)
    elif session_id is not None and str(session_id).strip():
        resolved = build_thread_id(session_id=session_id, user_id=user_id)
    else:
        raise ValueError("Either session_id or thread_id must be provided")

    return {"configurable": {"thread_id": resolved}}
