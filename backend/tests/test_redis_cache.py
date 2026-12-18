"""
Tests for RedisCache — all tests use a mocked Redis client so they run
without a real Redis server (unit tests, not integration tests).

Integration tests that require a live Redis are marked @pytest.mark.integration
and skipped by default.
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

from services.redis_cache import RedisCache


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_redis():
    """Returns a mocked async Redis client."""
    r = AsyncMock()
    return r


@pytest.fixture
def cache_with_mock(mock_redis):
    """RedisCache instance whose internal client is replaced with a mock."""
    c = RedisCache()
    c._client = mock_redis
    return c


# ── get() ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_cache_hit(cache_with_mock, mock_redis):
    payload = {"rows": 100, "cols": 5}
    mock_redis.get.return_value = json.dumps(payload)
    result = await cache_with_mock.get("test:key")
    assert result == payload
    mock_redis.get.assert_called_once_with("test:key")


@pytest.mark.asyncio
async def test_get_cache_miss(cache_with_mock, mock_redis):
    mock_redis.get.return_value = None
    result = await cache_with_mock.get("test:key")
    assert result is None


@pytest.mark.asyncio
async def test_get_invalid_json_returns_none(cache_with_mock, mock_redis):
    mock_redis.get.return_value = "not-json{"
    result = await cache_with_mock.get("test:key")
    assert result is None


@pytest.mark.asyncio
async def test_get_redis_error_returns_none(cache_with_mock, mock_redis):
    mock_redis.get.side_effect = ConnectionError("Redis unreachable")
    result = await cache_with_mock.get("test:key")
    assert result is None  # must not raise


# ── set() ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_set_success(cache_with_mock, mock_redis):
    mock_redis.set.return_value = True
    ok = await cache_with_mock.set("test:key", {"a": 1}, ttl=60)
    assert ok is True
    mock_redis.set.assert_called_once()
    args, kwargs = mock_redis.set.call_args
    assert args[0] == "test:key"
    assert json.loads(args[1]) == {"a": 1}
    assert kwargs.get("ex") == 60


@pytest.mark.asyncio
async def test_set_uses_default_ttl(cache_with_mock, mock_redis):
    mock_redis.set.return_value = True
    await cache_with_mock.set("k", "v")
    _, kwargs = mock_redis.set.call_args
    from core.config import settings
    assert kwargs.get("ex") == settings.REDIS_CACHE_TTL


@pytest.mark.asyncio
async def test_set_serialises_non_json_types(cache_with_mock, mock_redis):
    """datetime and numpy-like objects get str() via default=str."""
    mock_redis.set.return_value = True
    import datetime
    ok = await cache_with_mock.set("k", {"dt": datetime.datetime(2024, 1, 1)})
    assert ok is True


@pytest.mark.asyncio
async def test_set_redis_error_returns_false(cache_with_mock, mock_redis):
    mock_redis.set.side_effect = ConnectionError("down")
    ok = await cache_with_mock.set("k", {"x": 1})
    assert ok is False  # must not raise


# ── delete() ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delete_success(cache_with_mock, mock_redis):
    mock_redis.delete.return_value = 1
    ok = await cache_with_mock.delete("test:key")
    assert ok is True
    mock_redis.delete.assert_called_once_with("test:key")


@pytest.mark.asyncio
async def test_delete_error_returns_false(cache_with_mock, mock_redis):
    mock_redis.delete.side_effect = ConnectionError("down")
    ok = await cache_with_mock.delete("k")
    assert ok is False


# ── exists() ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_exists_true(cache_with_mock, mock_redis):
    mock_redis.exists.return_value = 1
    assert await cache_with_mock.exists("k") is True


@pytest.mark.asyncio
async def test_exists_false(cache_with_mock, mock_redis):
    mock_redis.exists.return_value = 0
    assert await cache_with_mock.exists("k") is False


@pytest.mark.asyncio
async def test_exists_error_returns_false(cache_with_mock, mock_redis):
    mock_redis.exists.side_effect = ConnectionError("down")
    assert await cache_with_mock.exists("k") is False


# ── publish() ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_publish_serialises_payload(cache_with_mock, mock_redis):
    mock_redis.publish = AsyncMock()
    msg = {"status": "running", "progress": 42}
    await cache_with_mock.publish("job:progress:abc", msg)
    mock_redis.publish.assert_called_once()
    _, args, _ = mock_redis.publish.mock_calls[0]
    # Second argument is the serialised JSON
    assert json.loads(args[1]) == msg


@pytest.mark.asyncio
async def test_publish_error_is_swallowed(cache_with_mock, mock_redis):
    mock_redis.publish = AsyncMock(side_effect=ConnectionError("down"))
    # Must not raise
    await cache_with_mock.publish("ch", {"x": 1})


# ── Key helpers ───────────────────────────────────────────────────────────────

def test_dataset_meta_key():
    key = RedisCache.dataset_meta_key("abc-123")
    assert key == "ds:meta:abc-123"


def test_query_result_key():
    key = RedisCache.query_result_key("job-1", "hash123")
    assert key == "qr:job-1:hash123"


def test_job_channel():
    ch = RedisCache.job_channel("job-xyz")
    assert ch == "job:progress:job-xyz"


# ── Round-trip get/set ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_round_trip(cache_with_mock, mock_redis):
    """set then get must return the original value."""
    stored: dict = {}

    async def fake_set(key, value, ex=None):
        stored[key] = value
        return True

    async def fake_get(key):
        return stored.get(key)

    mock_redis.set.side_effect = fake_set
    mock_redis.get.side_effect = fake_get

    data = {"rows": 500, "cols": 10, "memory_mb": 1.5}
    await cache_with_mock.set("test:round", data, ttl=300)
    result = await cache_with_mock.get("test:round")
    assert result == data


# ── Integration marker (skipped unless REDIS_URL is live) ─────────────────────

@pytest.mark.integration
@pytest.mark.skipif(True, reason="Requires a live Redis server. Run with: pytest -m integration")
@pytest.mark.asyncio
async def test_live_redis_ping():
    """Requires a real Redis server. Run with: pytest -m integration"""
    from services.redis_cache import cache as live_cache
    result = await live_cache.client.ping()
    assert result is True
