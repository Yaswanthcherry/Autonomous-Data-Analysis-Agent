"""
Safe, versioned dataset transformations and risky-action detection.

All state-mutating operations read from `active_file_path`, operate on a copy
(`df.copy()`), and write to a new versioned file — NEVER mutating or
overwriting the original uploaded dataset.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Optional

import numpy as np
import pandas as pd
from loguru import logger

from app.memory.analysis_memory import AnalysisMemory

# Bounded in-process DataFrame LRU cache keyed by (path, mtime_ns, size, optimize_dtypes)
_DF_CACHE_MAX_ENTRIES = 8
_DF_CACHE_MAX_FILE_BYTES = 250 * 1024 * 1024
_DF_CACHE_LOCK = threading.Lock()
_DF_CACHE: OrderedDict[tuple[str, int, int, bool], pd.DataFrame] = OrderedDict()
_DF_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0}

# Sensitive column name patterns for export gating
_SENSITIVE_COL_PATTERNS = re.compile(
    r"(email|phone|ssn|social_security|password|secret|token|"
    r"address|dob|birth|salary|income|credit|card|name)",
    re.IGNORECASE,
)

# Risky intent regexes
_DROP_COL_RE = re.compile(
    r"\b(drop|remove|delete)\b.*\b(col|column|columns|feature|features)\b"
    r"|\b(drop|remove|delete)\s+`?([a-zA-Z0-9_]+)`?",
    re.IGNORECASE,
)
_DROP_ROW_RE = re.compile(
    r"\b(drop|remove|delete|filter out|purge)\b.*\b"
    r"(row|rows|record|records|null|nulls|missing|na|nan|duplicate|duplicates|outlier|outliers)\b"
    r"|\bclean\s+(the\s+)?(dataset|data|missing|duplicates)\b",
    re.IGNORECASE,
)
_OVERWRITE_RE = re.compile(
    r"\b(overwrite|replace|mutate|modify\s+in\s+place|save\s+over)\b.*"
    r"\b(original|dataset|file|source)\b"
    r"|\boverwrite\b",
    re.IGNORECASE,
)
_ML_TRAIN_RE = re.compile(
    r"\b(train|retrain|fit|run)\b.*\b"
    r"(ml|machine\s+learning|model|models|xgboost|lightgbm|random\s+forest|"
    r"classifier|regressor|automl)\b"
    r"|\b(run|start|execute)\s+(expensive\s+)?(model\s+)?training\b",
    re.IGNORECASE,
)
_EXPORT_RE = re.compile(
    r"\b(export|dump|extract|download)\b.*\b"
    r"(data|dataset|csv|json|xlsx|excel|pii|sensitive|records|rows|table)\b"
    r"|\bexport\s+(the\s+)?(cleaned\s+)?(dataset|data|csv|table)\b",
    re.IGNORECASE,
)


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast wide int64/float64 columns safely to reduce in-memory footprint
    without altering column names or row counts.
    """
    out = df.copy(deep=False)
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            out[col] = pd.to_numeric(series, downcast="integer")
        elif pd.api.types.is_float_dtype(series):
            out[col] = pd.to_numeric(series, downcast="float")
    return out


def invalidate_dataframe_cache(file_path: Optional[str] = None) -> int:
    """
    Evict cached DataFrames for a specific file path (or clear all entries when None).
    Returns number of evicted entries.
    """
    with _DF_CACHE_LOCK:
        if file_path is None:
            count = len(_DF_CACHE)
            _DF_CACHE.clear()
            return count

        resolved = str(Path(file_path).resolve())
        keys_to_remove = [k for k in _DF_CACHE if k[0] == resolved]
        for k in keys_to_remove:
            _DF_CACHE.pop(k, None)
        return len(keys_to_remove)


def get_dataframe_cache_stats() -> dict[str, int]:
    """Return in-process DataFrame loader cache metrics."""
    with _DF_CACHE_LOCK:
        return {
            "hits": _DF_CACHE_STATS["hits"],
            "misses": _DF_CACHE_STATS["misses"],
            "evictions": _DF_CACHE_STATS["evictions"],
            "entries": len(_DF_CACHE),
            "max_entries": _DF_CACHE_MAX_ENTRIES,
        }


def load_dataframe(
    file_path: str,
    file_type: Optional[str] = None,
    *,
    use_cache: bool = True,
    optimize_dtypes: bool = False,
) -> pd.DataFrame:
    """
    Load a dataset from disk into a DataFrame, using a bounded thread-safe LRU
    cache keyed by `(resolved_path, mtime_ns, size, optimize_dtypes)`.
    """
    ext = (file_type or Path(file_path).suffix.lstrip(".")).lower()
    if ext not in ("csv", "xlsx", "xls", "json"):
        raise ValueError(f"Unsupported dataset format: '{ext}'")

    resolved = str(Path(file_path).resolve())
    cache_key: Optional[tuple[str, int, int, bool]] = None
    if use_cache and os.path.exists(resolved):
        st = os.stat(resolved)
        if st.st_size <= _DF_CACHE_MAX_FILE_BYTES:
            cache_key = (
                resolved,
                int(st.st_mtime_ns),
                int(st.st_size),
                optimize_dtypes,
            )
            with _DF_CACHE_LOCK:
                cached = _DF_CACHE.get(cache_key)
                if cached is not None:
                    _DF_CACHE.move_to_end(cache_key)
                    _DF_CACHE_STATS["hits"] += 1
                    return cached.copy(deep=False)

    if ext == "csv":
        df = pd.read_csv(file_path)
    elif ext in ("xlsx", "xls"):
        df = pd.read_excel(file_path)
    else:
        df = pd.read_json(file_path)

    if optimize_dtypes:
        df = downcast_dataframe(df)

    if cache_key is not None:
        with _DF_CACHE_LOCK:
            _DF_CACHE_STATS["misses"] += 1
            _DF_CACHE[cache_key] = df
            _DF_CACHE.move_to_end(cache_key)
            while len(_DF_CACHE) > _DF_CACHE_MAX_ENTRIES:
                _DF_CACHE.popitem(last=False)
                _DF_CACHE_STATS["evictions"] += 1
        return df.copy(deep=False)

    return df


def load_csv_chunked_summary(
    file_path: str,
    *,
    chunksize: int = 50_000,
    categorical_top_k: int = 5,
    optimize_dtypes: bool = True,
) -> dict[str, Any]:
    """
    Stream a large CSV in `chunksize` batches to compute shape, nulls, numeric
    running moments (mean/std/min/max/sum), and categorical top values with O(chunk)
    memory overhead—never materializing the full table or placing DataFrames in state.
    """
    effective_chunk = max(1, int(chunksize))
    total_rows = 0
    chunk_count = 0
    col_names: list[str] = []
    col_state: dict[str, dict[str, Any]] = {}
    est_bytes = 0

    for chunk in pd.read_csv(file_path, chunksize=effective_chunk):
        if optimize_dtypes:
            chunk = downcast_dataframe(chunk)
        if not col_names:
            col_names = [str(c) for c in chunk.columns]
            for name in col_names:
                col_state[name] = {
                    "dtype": str(chunk[name].dtype),
                    "is_numeric": bool(pd.api.types.is_numeric_dtype(chunk[name])),
                    "null_count": 0,
                    "count": 0,
                    "mean": 0.0,
                    "m2": 0.0,
                    "sum": 0.0,
                    "min": None,
                    "max": None,
                    "value_counts": {},
                }

        chunk_len = int(len(chunk))
        total_rows += chunk_len
        chunk_count += 1
        est_bytes += int(chunk.memory_usage(deep=False).sum())

        for name in col_names:
            series = chunk[name]
            st = col_state[name]
            nulls = int(series.isna().sum())
            st["null_count"] += nulls

            if st["is_numeric"]:
                non_null = (
                    pd.to_numeric(series, errors="coerce")
                    .dropna()
                    .to_numpy(dtype=float)
                )
                n_b = int(non_null.size)
                if n_b == 0:
                    continue
                b_sum = float(np.sum(non_null))
                b_mean = float(np.mean(non_null))
                b_m2 = float(np.sum((non_null - b_mean) ** 2))
                b_min = float(np.min(non_null))
                b_max = float(np.max(non_null))

                n_a = st["count"]
                if n_a == 0:
                    st["count"] = n_b
                    st["mean"] = b_mean
                    st["m2"] = b_m2
                    st["sum"] = b_sum
                    st["min"] = b_min
                    st["max"] = b_max
                else:
                    n_ab = n_a + n_b
                    delta = b_mean - st["mean"]
                    st["mean"] = st["mean"] + delta * (n_b / n_ab)
                    st["m2"] = st["m2"] + b_m2 + (delta * delta) * (n_a * n_b / n_ab)
                    st["count"] = n_ab
                    st["sum"] += b_sum
                    st["min"] = min(st["min"], b_min)
                    st["max"] = max(st["max"], b_max)
            else:
                vc = (
                    series.dropna()
                    .astype(str)
                    .value_counts()
                    .head(categorical_top_k * 2)
                )
                counts = st["value_counts"]
                for k, v in vc.items():
                    counts[str(k)] = counts.get(str(k), 0) + int(v)
                if len(counts) > categorical_top_k * 10:
                    top_trimmed = dict(
                        sorted(counts.items(), key=lambda x: x[1], reverse=True)[
                            : categorical_top_k * 4
                        ]
                    )
                    st["value_counts"] = top_trimmed

    columns_summary: list[dict[str, Any]] = []
    for name in col_names:
        st = col_state[name]
        null_cnt = st["null_count"]
        entry: dict[str, Any] = {
            "name": name,
            "dtype": st["dtype"],
            "null_count": null_cnt,
            "null_pct": (
                round((null_cnt / total_rows) * 100.0, 2) if total_rows else 0.0
            ),
        }
        if st["is_numeric"]:
            cnt = st["count"]
            std = (
                math.sqrt(st["m2"] / (cnt - 1))
                if cnt > 1
                else (0.0 if cnt == 1 else None)
            )
            entry.update(
                {
                    "kind": "numeric",
                    "mean": round(st["mean"], 6) if cnt else None,
                    "std": round(std, 6) if std is not None else None,
                    "sum": round(st["sum"], 6) if cnt else None,
                    "min": round(st["min"], 6) if st["min"] is not None else None,
                    "max": round(st["max"], 6) if st["max"] is not None else None,
                }
            )
        else:
            sorted_top = sorted(
                st["value_counts"].items(), key=lambda x: x[1], reverse=True
            )[:categorical_top_k]
            entry.update(
                {
                    "kind": "categorical",
                    "top_values": {k: v for k, v in sorted_top},
                }
            )
        columns_summary.append(entry)

    return {
        "rows": total_rows,
        "cols": len(col_names),
        "chunks_processed": chunk_count,
        "chunksize": effective_chunk,
        "estimated_chunk_memory_mb": round(est_bytes / 1_048_576, 3),
        "file_size_bytes": (
            os.path.getsize(file_path) if os.path.exists(file_path) else 0
        ),
        "columns": columns_summary,
    }


def save_versioned_dataframe(
    df: pd.DataFrame,
    original_file_path: str,
    dataset_id: str,
    next_version: int,
) -> str:
    """
    Save `df` to a new versioned copy next to `original_file_path`
    (inside a `versions/` subdirectory). Never overwrites the original file.
    """
    orig = Path(original_file_path)
    versions_dir = orig.parent / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    ext = orig.suffix.lower() or ".csv"
    safe_ds_id = re.sub(r"[^a-zA-Z0-9_-]", "_", dataset_id or orig.stem)
    versioned_path = versions_dir / f"{safe_ds_id}_v{next_version}{ext}"

    if ext == ".csv":
        df.to_csv(versioned_path, index=False)
    elif ext in (".xlsx", ".xls"):
        df.to_excel(versioned_path, index=False)
    elif ext == ".json":
        df.to_json(versioned_path, orient="records", indent=2)
    else:
        versioned_path = versions_dir / f"{safe_ds_id}_v{next_version}.csv"
        df.to_csv(versioned_path, index=False)

    invalidate_dataframe_cache(str(versioned_path))
    logger.info(
        f"[versioning] Saved v{next_version} copy ({df.shape[0]}x{df.shape[1]}) "
        f"to {versioned_path} (original preserved at {original_file_path})"
    )
    return str(versioned_path)


def detect_risky_operation(
    question: str,
    schema_columns: list[dict[str, Any]],
    row_count: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """
    Inspect a user request and determine if it requires a Human-in-the-Loop
    approval gate before execution.

    Returns a structured `proposed_action` dict if risky, or None if read-only.
    """
    q = (question or "").strip()
    if not q:
        return None

    matched_cols = AnalysisMemory.match_columns_in_text(q, schema_columns)

    # 1. Overwrite attempt (highest severity — always converted to versioned copy)
    if _OVERWRITE_RE.search(q):
        return {
            "action_type": "overwrite_dataset",
            "risk_category": "overwrite_dataset",
            "risk_level": "high",
            "description": (
                "Modify dataset and save output as a new versioned copy "
                "(original dataset remains protected and immutable)."
            ),
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": True,
            "requested_prompt": q,
        }

    # 2. Dropping columns or rows / destructive cleaning
    if _DROP_COL_RE.search(q) or _DROP_ROW_RE.search(q):
        if _DROP_COL_RE.search(q) and matched_cols:
            action_type = "drop_columns"
            desc = (
                f"Drop column(s) {matched_cols} on a new versioned copy of the dataset."
            )
        elif "null" in q.lower() or "missing" in q.lower():
            action_type = "drop_missing_rows"
            desc = "Drop rows containing missing values on a new versioned copy of the dataset."
        elif "duplicate" in q.lower():
            action_type = "drop_duplicates"
            desc = "Drop duplicate rows on a new versioned copy of the dataset."
        elif _DROP_COL_RE.search(q):
            action_type = "drop_columns"
            desc = "Drop specified column(s) on a new versioned copy of the dataset."
        else:
            action_type = "destructive_cleaning"
            desc = (
                "Perform data cleaning (drop empty columns, duplicates, and nulls) "
                "on a versioned copy."
            )

        return {
            "action_type": action_type,
            "risk_category": "drop_data",
            "risk_level": "high",
            "description": desc,
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": True,
            "requested_prompt": q,
        }

    # 3. Expensive ML model training
    if _ML_TRAIN_RE.search(q):
        return {
            "action_type": "train_ml_models",
            "risk_category": "ml_training",
            "risk_level": "medium",
            "description": (
                "Run multi-model ML training pipeline (Logistic/Linear, Random Forest, "
                "XGBoost, LightGBM) on the active dataset."
            ),
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": False,
            "requested_prompt": q,
        }

    # 4. Exporting potentially sensitive data
    if _EXPORT_RE.search(q):
        sensitive_cols = [
            c["name"]
            for c in schema_columns
            if c.get("name") and _SENSITIVE_COL_PATTERNS.search(str(c["name"]))
        ]
        return {
            "action_type": "export_sensitive_data",
            "risk_category": "export_sensitive_data",
            "risk_level": "high" if sensitive_cols else "medium",
            "description": (
                "Export dataset records"
                + (
                    f" (contains sensitive fields: {sensitive_cols})"
                    if sensitive_cols
                    else ""
                )
                + "."
            ),
            "target_columns": matched_cols or sensitive_cols,
            "sensitive_columns": sensitive_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": False,
            "requested_prompt": q,
        }

    return None


def apply_versioned_cleaning(
    df: pd.DataFrame,
    proposed_action: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute a destructive cleaning / drop / transform action on `df.copy()`.
    Pandas 3.0 safe (no chained `inplace=True`).
    """
    work_df = df.copy()
    original_shape = list(work_df.shape)
    action_type = proposed_action.get("action_type", "destructive_cleaning")
    target_cols = proposed_action.get("target_columns") or []
    actions_log: list[dict[str, Any]] = []

    if action_type == "drop_columns":
        existing = [c for c in target_cols if c in work_df.columns]
        if existing:
            work_df = work_df.drop(columns=existing)
            actions_log.append({"action": "drop_columns", "columns": existing})
        else:
            # Drop completely empty columns if no specific column matched
            empty_cols = work_df.columns[work_df.isna().all()].tolist()
            if empty_cols:
                work_df = work_df.drop(columns=empty_cols)
                actions_log.append(
                    {"action": "drop_empty_columns", "columns": empty_cols}
                )

    elif action_type == "drop_missing_rows":
        subset = [c for c in target_cols if c in work_df.columns] or None
        before = len(work_df)
        work_df = work_df.dropna(subset=subset).reset_index(drop=True)
        removed = before - len(work_df)
        actions_log.append(
            {
                "action": "drop_missing_rows",
                "columns": subset,
                "rows_removed": removed,
            }
        )

    elif action_type == "drop_duplicates":
        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        removed = before - len(work_df)
        actions_log.append({"action": "drop_duplicates", "rows_removed": removed})

    else:
        # General destructive cleaning / overwrite-safe copy
        empty_cols = work_df.columns[work_df.isna().all()].tolist()
        if empty_cols:
            work_df = work_df.drop(columns=empty_cols)
            actions_log.append({"action": "drop_empty_columns", "columns": empty_cols})

        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        dup_removed = before - len(work_df)
        if dup_removed:
            actions_log.append(
                {"action": "drop_duplicates", "rows_removed": dup_removed}
            )

        for col in work_df.columns:
            if pd.api.types.is_numeric_dtype(work_df[col]):
                n_null = int(work_df[col].isna().sum())
                if n_null > 0:
                    med = work_df[col].median()
                    work_df[col] = work_df[col].fillna(med)
                    actions_log.append(
                        {
                            "action": "fill_numeric_null",
                            "column": col,
                            "filled": n_null,
                            "value": round(float(med), 4) if pd.notna(med) else None,
                        }
                    )
            else:
                n_null = int(work_df[col].isna().sum())
                if n_null > 0:
                    mode_vals = work_df[col].mode()
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    work_df[col] = work_df[col].fillna(fill_val)
                    actions_log.append(
                        {
                            "action": "fill_categorical_null",
                            "column": col,
                            "filled": n_null,
                            "value": str(fill_val),
                        }
                    )

    summary = {
        "original_shape": original_shape,
        "new_shape": list(work_df.shape),
        "rows_removed": original_shape[0] - work_df.shape[0],
        "cols_removed": original_shape[1] - work_df.shape[1],
        "actions": actions_log,
    }
    return work_df, summary
