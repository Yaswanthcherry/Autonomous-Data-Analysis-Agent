"""
Dataset Context Manager — builds and caches lightweight dataset metadata.

Stores in Redis (TTL=REDIS_CACHE_TTL) so that the Fast Query Engine
and Query Router can answer simple questions without reading the file.

Cache key: RedisCache.dataset_meta_key(dataset_id)
"""

from __future__ import annotations

from collections import OrderedDict
import os
import threading
from typing import Any, Optional

import pandas as pd
from loguru import logger

from services.redis_cache import cache

_LOCAL_META_MAX_ENTRIES = 64
_LOCAL_META_LOCK = threading.Lock()
_LOCAL_META_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


class DatasetContextManager:
    """
    Builds a metadata dict from a DataFrame and caches it in Redis + bounded local LRU.
    Supports optional `dataset_version` scoping so `_v1`/`_v2` mutations never serve stale stats.
    """

    async def get_or_build(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        file_path: str,
        dataset_version: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Return cached metadata if available (Redis or local LRU), otherwise build and cache it.
        """
        key = cache.dataset_meta_key(dataset_id, dataset_version)
        cached = await self.get_cached(dataset_id, dataset_version=dataset_version)
        if cached is not None:
            logger.debug(f"[ctx:hit]  dataset_id={dataset_id[:8]}")
            return cached

        logger.debug(f"[ctx:miss] dataset_id={dataset_id[:8]} — building metadata")
        meta = self._build(df, file_path)
        self.set_local_cached(dataset_id, meta, dataset_version=dataset_version)
        await cache.set(key, meta)
        return meta

    async def get_cached(
        self,
        dataset_id: str,
        dataset_version: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Return metadata if already cached (local LRU first, then Redis)."""
        key = cache.dataset_meta_key(dataset_id, dataset_version)
        with _LOCAL_META_LOCK:
            local = _LOCAL_META_CACHE.get(key)
            if local is not None:
                _LOCAL_META_CACHE.move_to_end(key)
                return dict(local)
        cached = await cache.get(key)
        if cached is not None:
            self.set_local_cached(dataset_id, cached, dataset_version=dataset_version)
            return cached
        return None

    async def invalidate(
        self,
        dataset_id: str,
        dataset_version: Optional[int] = None,
    ) -> None:
        """Evict cached metadata from both local LRU and Redis."""
        evicted_keys = self.invalidate_local(
            dataset_id, dataset_version=dataset_version
        )
        redis_keys = set(evicted_keys) | {
            cache.dataset_meta_key(dataset_id, dataset_version)
        }
        for r_key in redis_keys:
            await cache.delete(r_key)
        logger.info(f"[ctx:evict] dataset_id={dataset_id[:8]} keys={len(redis_keys)}")

    @staticmethod
    def set_local_cached(
        dataset_id: str,
        meta: dict[str, Any],
        dataset_version: Optional[int] = None,
    ) -> None:
        key = cache.dataset_meta_key(dataset_id, dataset_version)
        with _LOCAL_META_LOCK:
            _LOCAL_META_CACHE[key] = dict(meta)
            _LOCAL_META_CACHE.move_to_end(key)
            while len(_LOCAL_META_CACHE) > _LOCAL_META_MAX_ENTRIES:
                _LOCAL_META_CACHE.popitem(last=False)

    @staticmethod
    def invalidate_local(
        dataset_id: str,
        dataset_version: Optional[int] = None,
    ) -> list[str]:
        """Synchronously evict local metadata cache entries (used by sync workflow nodes)."""
        base_prefix = f"ds:meta:{dataset_id}"
        removed: list[str] = []
        with _LOCAL_META_LOCK:
            if dataset_version is not None:
                ver_key = cache.dataset_meta_key(dataset_id, dataset_version)
                for candidate in (ver_key, base_prefix):
                    if candidate in _LOCAL_META_CACHE:
                        _LOCAL_META_CACHE.pop(candidate, None)
                        removed.append(candidate)
            else:
                for k in list(_LOCAL_META_CACHE.keys()):
                    if k == base_prefix or k.startswith(f"{base_prefix}:v"):
                        _LOCAL_META_CACHE.pop(k, None)
                        removed.append(k)
        return removed

    # ── Internal ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build(df: pd.DataFrame, file_path: str) -> dict[str, Any]:
        """Compute lightweight metadata from a DataFrame — no LLM calls."""
        rows, cols = df.shape
        file_size_bytes = os.path.getsize(file_path) if os.path.exists(file_path) else 0

        columns: list[dict[str, Any]] = []
        for col in df.columns:
            series = df[col]
            dtype_str = str(series.dtype)
            null_count = int(series.isna().sum())

            if pd.api.types.is_numeric_dtype(series):
                kind = "numeric"
                stats: dict[str, Any] = {
                    "mean": _safe_float(series.mean()),
                    "std": _safe_float(series.std()),
                    "min": _safe_float(series.min()),
                    "max": _safe_float(series.max()),
                    "median": _safe_float(series.median()),
                    "sum": _safe_float(series.sum()),
                    "q25": _safe_float(series.quantile(0.25)),
                    "q75": _safe_float(series.quantile(0.75)),
                }
            elif pd.api.types.is_datetime64_any_dtype(series):
                kind = "datetime"
                stats = {
                    "min": str(series.min()) if not series.isna().all() else None,
                    "max": str(series.max()) if not series.isna().all() else None,
                }
            else:
                kind = "categorical"
                vc = series.value_counts()
                stats = {
                    "top_values": {str(k): int(v) for k, v in vc.head(10).items()},
                    "mode": str(vc.index[0]) if len(vc) > 0 else None,
                }

            columns.append(
                {
                    "name": col,
                    "dtype": dtype_str,
                    "kind": kind,
                    "null_count": null_count,
                    "null_pct": round(null_count / rows * 100, 2) if rows > 0 else 0.0,
                    "unique_count": int(series.nunique()),
                    "stats": stats,
                }
            )

        # Summary statistics about the whole dataset
        numeric_cols = [c["name"] for c in columns if c["kind"] == "numeric"]
        categorical_cols = [c["name"] for c in columns if c["kind"] == "categorical"]
        datetime_cols = [c["name"] for c in columns if c["kind"] == "datetime"]
        total_nulls = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        return {
            "rows": rows,
            "cols": cols,
            "file_size_bytes": file_size_bytes,
            "duplicate_rows": duplicate_rows,
            "total_nulls": total_nulls,
            "null_pct_overall": (
                round(total_nulls / (rows * cols) * 100, 2) if rows * cols > 0 else 0.0
            ),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1_048_576, 3),
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_cols": datetime_cols,
            "columns": columns,
            # Lookup index: column-name → column dict (built at runtime, not stored)
            # callers use get_column() helper
        }

    @staticmethod
    def get_column(meta: dict[str, Any], col_name: str) -> Optional[dict[str, Any]]:
        """Return a single column dict from cached metadata by name."""
        for col in meta.get("columns", []):
            if col["name"].lower() == col_name.lower():
                return col
        return None


def _safe_float(val: Any) -> Optional[float]:
    """Convert numpy scalar to Python float, return None for NaN/inf."""
    try:
        f = float(val)
        if f != f:  # NaN check
            return None
        if abs(f) == float("inf"):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None
