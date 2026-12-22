"""
Dataset Context Manager — builds and caches lightweight dataset metadata.

Stores in Redis (TTL=REDIS_CACHE_TTL) so that the Fast Query Engine
and Query Router can answer simple questions without reading the file.

Cache key: RedisCache.dataset_meta_key(dataset_id)
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd
from loguru import logger

from services.redis_cache import cache


class DatasetContextManager:
    """
    Builds a metadata dict from a loaded DataFrame and caches it in Redis.
    Does NOT own the DataFrame — callers pass it in.
    """

    async def get_or_build(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        file_path: str,
    ) -> dict[str, Any]:
        """
        Return cached metadata if available, otherwise compute and cache it.
        This is the main entry-point used by the Fast Query Engine.
        """
        key = cache.dataset_meta_key(dataset_id)
        cached = await cache.get(key)
        if cached is not None:
            logger.debug(f"[ctx:hit]  dataset_id={dataset_id[:8]}")
            return cached

        logger.debug(f"[ctx:miss] dataset_id={dataset_id[:8]} — building metadata")
        meta = self._build(df, file_path)
        await cache.set(key, meta)
        return meta

    async def get_cached(self, dataset_id: str) -> Optional[dict[str, Any]]:
        """Return metadata only if already cached — no file I/O."""
        return await cache.get(cache.dataset_meta_key(dataset_id))

    async def invalidate(self, dataset_id: str) -> None:
        """Evict cached metadata (call after dataset replacement)."""
        await cache.delete(cache.dataset_meta_key(dataset_id))
        logger.info(f"[ctx:evict] dataset_id={dataset_id[:8]}")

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
