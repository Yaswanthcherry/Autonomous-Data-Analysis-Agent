"""
Redis cache service — async JSON cache with TTL, hit/miss logging, and pub/sub helpers.
Uses redis.asyncio (already in requirements as redis==8.0.1).
"""

from __future__ import annotations

import json
from typing import Any, Optional

import redis.asyncio as redis
from loguru import logger

from core.config import settings


class RedisCache:
    """
    Async Redis wrapper for JSON caching and pub/sub event broadcasting.
    Follows the existing singleton-per-request pattern used by the DB session.
    """

    def __init__(self) -> None:
        self._client: Optional[redis.Redis] = None

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    async def get(self, key: str) -> Optional[Any]:
        """Return deserialized JSON value, or None on miss / error."""
        try:
            raw = await self.client.get(key)
            if raw is None:
                logger.debug(f"[cache:miss] {key}")
                return None
            logger.debug(f"[cache:hit]  {key}")
            return json.loads(raw)
        except Exception as exc:
            logger.warning(f"[cache:error] get {key}: {exc}")
            return None

    async def set(self, key: str, value: Any, ttl: int | None = None) -> bool:
        """Serialize value to JSON and store with optional TTL (seconds)."""
        ttl = ttl if ttl is not None else settings.REDIS_CACHE_TTL
        try:
            serialized = json.dumps(value, default=str)
            await self.client.set(key, serialized, ex=ttl)
            logger.debug(f"[cache:set]  {key} ttl={ttl}s")
            return True
        except Exception as exc:
            logger.warning(f"[cache:error] set {key}: {exc}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete a key."""
        try:
            await self.client.delete(key)
            logger.debug(f"[cache:del]  {key}")
            return True
        except Exception as exc:
            logger.warning(f"[cache:error] delete {key}: {exc}")
            return False

    async def exists(self, key: str) -> bool:
        """Check if a key exists without fetching the value."""
        try:
            return bool(await self.client.exists(key))
        except Exception as exc:
            logger.warning(f"[cache:error] exists {key}: {exc}")
            return False

    # ── Pub/Sub helpers ────────────────────────────────────────────────────────

    async def publish(self, channel: str, message: Any) -> None:
        """Publish a JSON-serialized message to a Redis channel."""
        try:
            payload = json.dumps(message, default=str)
            await self.client.publish(channel, payload)
        except Exception as exc:
            logger.warning(f"[cache:error] publish {channel}: {exc}")

    def pubsub(self) -> redis.client.PubSub:
        """Return a PubSub object for subscribing."""
        return self.client.pubsub()

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    # ── Convenience key helpers ────────────────────────────────────────────────

    @staticmethod
    def dataset_meta_key(dataset_id: str, dataset_version: Optional[int] = None) -> str:
        if dataset_version is None:
            return f"ds:meta:{dataset_id}"
        return f"ds:meta:{dataset_id}:v{int(dataset_version)}"

    @staticmethod
    def query_result_key(
        job_id: str, question_hash: str, dataset_version: Optional[int] = None
    ) -> str:
        if dataset_version is None:
            return f"qr:{job_id}:{question_hash}"
        return f"qr:{job_id}:v{int(dataset_version)}:{question_hash}"

    @staticmethod
    def job_channel(job_id: str) -> str:
        """Redis pub/sub channel name for pipeline progress events."""
        return f"job:progress:{job_id}"


# Module-level singleton — shared across the process lifetime
cache = RedisCache()
