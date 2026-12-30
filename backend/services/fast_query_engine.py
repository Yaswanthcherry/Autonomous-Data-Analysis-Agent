"""
Fast Query Engine — answers FAST_QUERY questions directly from cached metadata
or live DataFrame computation, bypassing the full agent pipeline entirely.

Response time target: <100ms for cached metadata, <500ms for live computation.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import re
import threading
from typing import Any, Optional

import pandas as pd

from app.retrieval.dataset_retriever import (
    resolve_best_column,
    validate_or_resolve_columns,
)
from services.dataset_context_manager import DatasetContextManager
from services.redis_cache import cache

ctx_mgr = DatasetContextManager()

_LOCAL_QUERY_MAX_ENTRIES = 128
_LOCAL_QUERY_LOCK = threading.Lock()
_LOCAL_QUERY_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


class FastQueryEngine:
    """
    Answers simple questions using cached dataset metadata or Pandas aggregation.
    Always returns a structured dict so the API layer can serialize it consistently.
    """

    @staticmethod
    def invalidate_local(job_id: Optional[str] = None) -> int:
        """Evict local query-result fallback entries for a job (or all if None)."""
        with _LOCAL_QUERY_LOCK:
            if job_id is None:
                n = len(_LOCAL_QUERY_CACHE)
                _LOCAL_QUERY_CACHE.clear()
                return n
            prefix = f"qr:{job_id}:"
            keys = [k for k in _LOCAL_QUERY_CACHE if k.startswith(prefix)]
            for k in keys:
                _LOCAL_QUERY_CACHE.pop(k, None)
            return len(keys)

    async def answer(
        self,
        question: str,
        dataset_id: str,
        job_id: str,
        df: Optional[pd.DataFrame] = None,
        file_path: str = "",
        dataset_version: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Main entry-point.

        1. Check Redis (and local LRU fallback) query-result cache scoped by version.
        2. If miss, fetch/build dataset metadata.
        3. Dispatch to the appropriate handler.
        4. Cache and return the result.
        """
        q_hash = _hash(question)
        cache_key = cache.query_result_key(
            job_id, q_hash, dataset_version=dataset_version
        )

        # ── Cache hit (local LRU first for sub-ms hits, then Redis) ────────────
        cached_result: Optional[dict[str, Any]] = None
        with _LOCAL_QUERY_LOCK:
            local_hit = _LOCAL_QUERY_CACHE.get(cache_key)
            if local_hit is not None:
                _LOCAL_QUERY_CACHE.move_to_end(cache_key)
                cached_result = dict(local_hit)
        if cached_result is None:
            cached_result = await cache.get(cache_key)
        if cached_result is not None:
            cached_result["from_cache"] = True
            return cached_result

        # ── Build / fetch metadata ─────────────────────────────────────────────
        if df is not None:
            if dataset_version is not None:
                meta = await ctx_mgr.get_or_build(
                    dataset_id, df, file_path, dataset_version=dataset_version
                )
            else:
                meta = await ctx_mgr.get_or_build(dataset_id, df, file_path)
        else:
            if dataset_version is not None:
                meta = await ctx_mgr.get_cached(
                    dataset_id, dataset_version=dataset_version
                )
            else:
                meta = await ctx_mgr.get_cached(dataset_id)
            if meta is None:
                return {
                    "answer": "Dataset metadata not available. Please run the full analysis first.",
                    "from_cache": False,
                    "requires_pipeline": True,
                }

        # ── Dispatch ───────────────────────────────────────────────────────────
        result = _dispatch(question, meta, df)
        result["from_cache"] = False

        # Cache in both local LRU and Redis for repeated identical questions
        with _LOCAL_QUERY_LOCK:
            _LOCAL_QUERY_CACHE[cache_key] = dict(result)
            _LOCAL_QUERY_CACHE.move_to_end(cache_key)
            while len(_LOCAL_QUERY_CACHE) > _LOCAL_QUERY_MAX_ENTRIES:
                _LOCAL_QUERY_CACHE.popitem(last=False)
        await cache.set(cache_key, result, ttl=600)  # 10-minute TTL for query results
        return result


# ── Dispatcher ─────────────────────────────────────────────────────────────────


def _dispatch(
    question: str,
    meta: dict[str, Any],
    df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    q = question.strip().lower()
    # Structural metadata queries never depend on a specific column target
    structural_handlers = [
        _handle_columns,
        _handle_dtypes,
        _handle_missing,
        _handle_duplicates,
        _handle_memory,
    ]
    for handler in structural_handlers:
        result = handler(q, meta)
        if result is not None:
            return result

    # Pre-execution column validation: reject hallucinated/missing explicit column refs
    cols = meta.get("columns") or []
    if cols:
        resolution = validate_or_resolve_columns(question, cols)
        if not resolution.is_valid:
            unknown = ", ".join(resolution.explicit_unknown_terms)
            sugg = (
                ", ".join(resolution.suggestions) if resolution.suggestions else "none"
            )
            return {
                "answer": (
                    f"Unknown or missing column reference `{unknown}` in dataset schema. "
                    f"Closest valid columns: {sugg}."
                ),
                "data": {
                    "invalid_columns": resolution.explicit_unknown_terms,
                    "suggestions": resolution.suggestions,
                    "matched_columns": resolution.matched_columns,
                },
                "requires_pipeline": False,
            }

    # Order matters — more specific analytical handlers before _handle_sample/_handle_shape
    handlers = [
        _handle_group_analysis,
        _handle_value_counts,
        _handle_unique,
        _handle_mean,
        _handle_sum,
        _handle_min,
        _handle_max,
        _handle_median,
        _handle_std,
        _handle_sample,
        _handle_shape,
    ]
    for handler in handlers:
        if handler == _handle_group_analysis:
            result = handler(q, meta, df)
        else:
            result = handler(q, meta)
        if result is not None:
            return result

    # Fallback — describe numeric columns generically
    return _handle_describe(q, meta)


def _handle_group_analysis(
    q: str,
    meta: dict[str, Any],
    df: Optional[pd.DataFrame],
) -> Optional[dict]:

    if df is None:
        return None

    # Detect grouping/analytical questions
    group_words = [
        "group",
        "grouped",
        "age group",
        "by age",
        "by category",
        "by region",
        "by gender",
        "by sex",
        "by class",
        "by department",
        "by month",
        "by year",
    ]

    analysis_words = [
        "survived",
        "survival",
        "highest",
        "lowest",
        "most",
        "least",
        "rate",
        "percentage",
        "percent",
        "compare",
        "comparison",
        "average",
        "mean",
        "total",
        "sum",
        "count",
    ]

    has_group_intent = any(word in q for word in group_words)
    has_analysis_intent = any(word in q for word in analysis_words)

    if not (has_group_intent and has_analysis_intent):
        return None

    # ---------------------------------------------------------
    # Find columns generically
    # ---------------------------------------------------------

    columns = {str(c).lower(): c for c in df.columns}

    age_col = columns.get("age")

    # Find likely target column
    target_col = None

    for name in ["survived", "survival", "target", "outcome"]:
        if name in columns:
            target_col = columns[name]
            break

    # ---------------------------------------------------------
    # Age-group analysis
    # ---------------------------------------------------------

    if age_col is not None and target_col is not None:

        age_keywords = [
            "age group",
            "age groups",
            "by age",
            "age-wise",
            "age wise",
            "ages",
        ]

        survival_keywords = [
            "survive",
            "survival",
            "survived",
        ]

        if any(word in q for word in age_keywords) and any(
            word in q for word in survival_keywords
        ):

            temp = df[[age_col, target_col]].copy()

            temp[age_col] = pd.to_numeric(temp[age_col], errors="coerce")

            temp[target_col] = pd.to_numeric(temp[target_col], errors="coerce")

            temp = temp.dropna(subset=[age_col, target_col])

            if temp.empty:
                return _ok(
                    "There is not enough valid Age/Survived data.",
                    {
                        "analysis": "age_group_survival",
                        "rows_used": 0,
                    },
                )

            bins = [
                0,
                12,
                18,
                30,
                45,
                60,
                float("inf"),
            ]

            labels = [
                "0-12",
                "13-18",
                "19-30",
                "31-45",
                "46-60",
                "60+",
            ]

            temp["age_group"] = pd.cut(
                temp[age_col],
                bins=bins,
                labels=labels,
                include_lowest=True,
            )

            grouped = (
                temp.groupby("age_group", observed=True)[target_col]
                .agg(
                    survival_rate="mean",
                    count="count",
                )
                .reset_index()
            )

            grouped["survival_percentage"] = (grouped["survival_rate"] * 100).round(2)

            grouped = grouped.sort_values(
                "survival_rate",
                ascending=False,
            )

            best = grouped.iloc[0]

            result_data = {
                "analysis": "age_group_survival",
                "group_column": age_col,
                "target_column": target_col,
                "rows_used": len(temp),
                "groups": grouped[
                    [
                        "age_group",
                        "count",
                        "survival_percentage",
                    ]
                ].to_dict("records"),
                "highest_survival_group": str(best["age_group"]),
                "highest_survival_rate": float(best["survival_percentage"]),
            }

            lines = []

            for _, row in grouped.iterrows():
                lines.append(
                    f"- **{row['age_group']}**: "
                    f"{row['survival_percentage']:.2f}% "
                    f"({int(row['count'])} passengers)"
                )

            answer = (
                "### Survival rate by age group\n\n" + "\n".join(lines) + "\n\n"
                f"**Highest survival rate:** "
                f"{best['age_group']} "
                f"({best['survival_percentage']:.2f}%)."
            )

            return _ok(
                answer,
                result_data,
            )

    return None


# ── Individual handlers ────────────────────────────────────────────────────────


def _handle_shape(q: str, meta: dict) -> Optional[dict]:
    if not re.search(
        r"\b(shape|size|row|column|record|sample|observation|how many|count)\b", q
    ):
        return None
    rows, cols = meta["rows"], meta["cols"]
    if re.search(r"\b(row|record|sample|observation)\b", q):
        return _ok(f"The dataset has **{rows:,} rows**.", {"rows": rows})
    if re.search(r"\bcolumn\b", q):
        return _ok(f"The dataset has **{cols} columns**.", {"cols": cols})
    return _ok(
        f"The dataset has **{rows:,} rows** and **{cols} columns**.",
        {"rows": rows, "cols": cols},
    )


def _handle_columns(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(column|field|variable|feature)\b", q):
        return None
    if not re.search(r"\b(name|list|what|which|all)\b", q):
        return None
    names = [c["name"] for c in meta["columns"]]
    return _ok(
        f"The dataset has {len(names)} columns: {', '.join(f'`{n}`' for n in names)}.",
        {"columns": names},
    )


def _handle_dtypes(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(dtype|dtypes|data.?types?|types?)\b", q):
        return None
    dtypes = {c["name"]: c["dtype"] for c in meta["columns"]}
    lines = "\n".join(f"- `{k}`: {v}" for k, v in dtypes.items())
    return _ok(f"Column data types:\n{lines}", {"dtypes": dtypes})


def _handle_missing(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(miss(ing)?|null|na\b|nan\b|empty|blank)\b", q):
        return None
    cols_with_nulls = [
        {"column": c["name"], "null_count": c["null_count"], "null_pct": c["null_pct"]}
        for c in meta["columns"]
        if c["null_count"] > 0
    ]
    total = meta["total_nulls"]
    if total == 0:
        return _ok(
            "No missing values found in the dataset. ✓",
            {"total_nulls": 0, "columns": []},
        )
    lines = "\n".join(
        f"- `{r['column']}`: {r['null_count']:,} ({r['null_pct']}%)"
        for r in cols_with_nulls
    )
    return _ok(
        f"**{total:,} missing values** across {len(cols_with_nulls)} columns:\n{lines}",
        {
            "total_nulls": total,
            "null_pct_overall": meta["null_pct_overall"],
            "columns": cols_with_nulls,
        },
    )


def _handle_duplicates(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\bduplicate\b", q):
        return None
    n = meta["duplicate_rows"]
    msg = (
        f"Found **{n:,} duplicate rows** in the dataset."
        if n > 0
        else "No duplicate rows found. ✓"
    )
    return _ok(msg, {"duplicate_rows": n})


def _handle_memory(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(memory|size|mb|megabyte)\b", q):
        return None
    mb = meta["memory_mb"]
    return _ok(f"Dataset memory usage: **{mb} MB**.", {"memory_mb": mb})


def _handle_mean(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(mean|average|avg)\b", q):
        return None
    col = _extract_column(q, meta)
    if col:
        val = col["stats"].get("mean")
        return _ok(
            (
                f"Mean of `{col['name']}`: **{val:,.4f}**"
                if val is not None
                else f"`{col['name']}` has no numeric mean."
            ),
            {"column": col["name"], "mean": val},
        )
    # All numeric columns
    results = {
        c["name"]: c["stats"].get("mean")
        for c in meta["columns"]
        if c["kind"] == "numeric"
    }
    lines = "\n".join(
        f"- `{k}`: {v:,.4f}" if v is not None else f"- `{k}`: N/A"
        for k, v in results.items()
    )
    return _ok(f"Mean values for all numeric columns:\n{lines}", {"means": results})


def _handle_sum(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\bsum\b", q):
        return None
    col = _extract_column(q, meta)
    if col and col["kind"] == "numeric":
        val = col["stats"].get("sum")
        return _ok(
            (
                f"Sum of `{col['name']}`: **{val:,.4f}**"
                if val is not None
                else f"`{col['name']}` has no numeric sum."
            ),
            {"column": col["name"], "sum": val},
        )
    return None


def _handle_min(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(min|minimum|smallest|lowest)\b", q):
        return None
    col = _extract_column(q, meta)
    if col:
        val = col["stats"].get("min")
        return _ok(
            f"Minimum of `{col['name']}`: **{val}**",
            {"column": col["name"], "min": val},
        )
    results = {
        c["name"]: c["stats"].get("min")
        for c in meta["columns"]
        if c["kind"] == "numeric"
    }
    lines = "\n".join(f"- `{k}`: {v}" for k, v in results.items())
    return _ok(f"Minimum values:\n{lines}", {"mins": results})


def _handle_max(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(max|maximum|largest|highest|biggest)\b", q):
        return None
    col = _extract_column(q, meta)
    if col:
        val = col["stats"].get("max")
        return _ok(
            f"Maximum of `{col['name']}`: **{val}**",
            {"column": col["name"], "max": val},
        )
    results = {
        c["name"]: c["stats"].get("max")
        for c in meta["columns"]
        if c["kind"] == "numeric"
    }
    lines = "\n".join(f"- `{k}`: {v}" for k, v in results.items())
    return _ok(f"Maximum values:\n{lines}", {"maxes": results})


def _handle_median(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\bmedian\b", q):
        return None
    col = _extract_column(q, meta)
    if col and col["kind"] == "numeric":
        val = col["stats"].get("median")
        return _ok(
            (
                f"Median of `{col['name']}`: **{val:,.4f}**"
                if val is not None
                else f"`{col['name']}` has no numeric median."
            ),
            {"column": col["name"], "median": val},
        )
    results = {
        c["name"]: c["stats"].get("median")
        for c in meta["columns"]
        if c["kind"] == "numeric"
    }
    lines = "\n".join(
        f"- `{k}`: {v:,.4f}" if v is not None else f"- `{k}`: N/A"
        for k, v in results.items()
    )
    return _ok(f"Median values:\n{lines}", {"medians": results})


def _handle_std(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(std|standard deviation|variance)\b", q):
        return None
    col = _extract_column(q, meta)
    if col and col["kind"] == "numeric":
        val = col["stats"].get("std")
        return _ok(
            (
                f"Std deviation of `{col['name']}`: **{val:,.4f}**"
                if val is not None
                else "N/A"
            ),
            {"column": col["name"], "std": val},
        )
    results = {
        c["name"]: c["stats"].get("std")
        for c in meta["columns"]
        if c["kind"] == "numeric"
    }
    lines = "\n".join(
        f"- `{k}`: {v:,.4f}" if v is not None else f"- `{k}`: N/A"
        for k, v in results.items()
    )
    return _ok(f"Standard deviations:\n{lines}", {"stds": results})


def _handle_unique(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\bunique\b", q):
        return None
    col = _extract_column(q, meta)
    if col:
        n = col["unique_count"]
        return _ok(
            f"`{col['name']}` has **{n:,} unique values**.",
            {"column": col["name"], "unique_count": n},
        )
    results = {c["name"]: c["unique_count"] for c in meta["columns"]}
    lines = "\n".join(f"- `{k}`: {v:,}" for k, v in results.items())
    return _ok(f"Unique value counts per column:\n{lines}", {"unique_counts": results})


def _handle_value_counts(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(value.?counts?|frequenc|top\s+\d+|most common)\b", q):
        return None
    col = _extract_column(q, meta)
    if col and col["kind"] == "categorical":
        tv = col["stats"].get("top_values", {})
        lines = "\n".join(f"- `{k}`: {v:,}" for k, v in tv.items())
        return _ok(
            f"Top values of `{col['name']}`:\n{lines}",
            {"column": col["name"], "top_values": tv},
        )
    return None


def _handle_sample(q: str, meta: dict) -> Optional[dict]:
    if not re.search(r"\b(sample|head|tail|first|last)\b", q):
        return None
    cols_summary = [
        {"name": c["name"], "dtype": c["dtype"], "kind": c["kind"]}
        for c in meta["columns"]
    ]
    return _ok(
        f"Dataset has {meta['rows']:,} rows × {meta['cols']} columns. "
        f"Column overview returned.",
        {"columns_summary": cols_summary},
    )


def _handle_describe(q: str, meta: dict) -> dict:
    numeric_summary = [
        {
            "column": c["name"],
            "mean": c["stats"].get("mean"),
            "std": c["stats"].get("std"),
            "min": c["stats"].get("min"),
            "max": c["stats"].get("max"),
        }
        for c in meta["columns"]
        if c["kind"] == "numeric"
    ]
    return _ok(
        f"Dataset overview: {meta['rows']:,} rows, {meta['cols']} columns, "
        f"{meta['total_nulls']:,} missing values. "
        f"{len(meta['numeric_cols'])} numeric, "
        f"{len(meta['categorical_cols'])} categorical, "
        f"{len(meta['datetime_cols'])} datetime columns.",
        {
            "summary": numeric_summary,
            "meta": {
                k: meta[k]
                for k in ["rows", "cols", "total_nulls", "duplicate_rows", "memory_mb"]
            },
        },
    )


# ── Helpers ────────────────────────────────────────────────────────────────────


def _extract_column(question: str, meta: dict) -> Optional[dict]:
    """
    Resolve a column name mentioned in `question` using word-boundary matching
    followed by hybrid BM25 + TF-IDF + synonym/typo ranking (preventing substring traps).
    """
    q_lower = question.lower()
    columns = meta.get("columns", [])
    if not columns:
        return None

    # 1. Whole-identifier boundary match (prevents e.g. 'age' matching 'average')
    for col in columns:
        name = str(col.get("name", "")).lower()
        if name and re.search(
            rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", q_lower
        ):
            return col

    # 2. Hybrid synonym / normalized multi-word / typo fallback
    best = resolve_best_column(question, columns)
    if best is not None:
        return best

    return None


def _ok(answer: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"answer": answer, "data": data, "requires_pipeline": False}


def _hash(text: str) -> str:
    return hashlib.sha1(
        text.strip().lower().encode(), usedforsecurity=False
    ).hexdigest()[:16]
