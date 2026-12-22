"""
Tests for FastQueryEngine — uses an in-memory DataFrame, no Redis required.
Patches the cache so tests stay fast and deterministic.
"""

import pytest
import pandas as pd
from unittest.mock import AsyncMock, patch

from services.fast_query_engine import (
    FastQueryEngine,
    _dispatch,
    _extract_column,
    _hash,
)
from services.dataset_context_manager import DatasetContextManager

# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 32, 45, 28, 52, None],
            "salary": [50000, 75000, 90000, 60000, 120000, 80000],
            "gender": ["M", "F", "M", "F", "M", "F"],
            "city": ["NYC", "LA", "NYC", "Chicago", "LA", "NYC"],
            "score": [8.5, 7.2, 9.1, 6.8, 8.9, 7.5],
        }
    )


@pytest.fixture
def meta(sample_df, tmp_path) -> dict:
    """Build metadata without Redis."""
    p = tmp_path / "data.csv"
    sample_df.to_csv(p, index=False)
    return DatasetContextManager._build(sample_df, str(p))


# ── DatasetContextManager unit tests ─────────────────────────────────────────


def test_meta_shape(meta, sample_df):
    assert meta["rows"] == len(sample_df)
    assert meta["cols"] == len(sample_df.columns)


def test_meta_column_kinds(meta):
    kinds = {c["name"]: c["kind"] for c in meta["columns"]}
    assert kinds["age"] == "numeric"
    assert kinds["salary"] == "numeric"
    assert kinds["score"] == "numeric"
    assert kinds["gender"] == "categorical"
    assert kinds["city"] == "categorical"


def test_meta_null_counts(meta):
    age_col = next(c for c in meta["columns"] if c["name"] == "age")
    assert age_col["null_count"] == 1
    assert age_col["null_pct"] > 0


def test_meta_numeric_stats(meta):
    salary_col = next(c for c in meta["columns"] if c["name"] == "salary")
    assert salary_col["stats"]["mean"] == pytest.approx(79166.666, rel=1e-3)
    assert salary_col["stats"]["min"] == 50000.0
    assert salary_col["stats"]["max"] == 120000.0


def test_meta_categorical_top_values(meta):
    city_col = next(c for c in meta["columns"] if c["name"] == "city")
    assert "NYC" in city_col["stats"]["top_values"]
    assert city_col["stats"]["top_values"]["NYC"] == 3


def test_get_column_by_name(meta):
    col = DatasetContextManager.get_column(meta, "salary")
    assert col is not None
    assert col["name"] == "salary"


def test_get_column_case_insensitive(meta):
    col = DatasetContextManager.get_column(meta, "SALARY")
    assert col is not None


def test_get_column_missing_returns_none(meta):
    col = DatasetContextManager.get_column(meta, "nonexistent")
    assert col is None


# ── Dispatch handler tests ─────────────────────────────────────────────────────


def test_dispatch_shape(meta):
    result = _dispatch("how many rows", meta)
    assert "rows" in result["answer"].lower() or "row" in result["answer"].lower()
    assert result["data"]["rows"] == 6


def test_dispatch_columns(meta):
    result = _dispatch("list all column names", meta)
    assert "age" in result["answer"]
    assert "salary" in result["answer"]


def test_dispatch_dtypes(meta):
    result = _dispatch("what are the data types?", meta)
    assert "dtype" in result["answer"].lower() or "type" in result["answer"].lower()


def test_dispatch_missing(meta):
    result = _dispatch("how many missing values?", meta)
    assert "missing" in result["answer"].lower() or "null" in result["answer"].lower()


def test_dispatch_no_missing(meta):
    # Make a meta with no nulls
    df_clean = pd.DataFrame({"a": [1, 2, 3]})
    clean_meta = DatasetContextManager._build(df_clean, "")
    result = _dispatch("how many missing values?", clean_meta)
    assert "no missing" in result["answer"].lower()


def test_dispatch_mean_all_cols(meta):
    result = _dispatch("what is the mean?", meta)
    assert "mean" in result["answer"].lower()


def test_dispatch_mean_specific_col(meta):
    result = _dispatch("what is the mean of salary", meta)
    assert "salary" in result["answer"]
    assert "79166" in result["answer"] or "79,166" in result["answer"]


def test_dispatch_min_specific_col(meta):
    result = _dispatch("what is the minimum of salary", meta)
    assert "50000" in result["answer"] or "50,000" in result["answer"]


def test_dispatch_max_specific_col(meta):
    result = _dispatch("what is the maximum of salary", meta)
    assert "120000" in result["answer"] or "120,000" in result["answer"]


def test_dispatch_median_specific_col(meta):
    result = _dispatch("what is the median salary", meta)
    assert "salary" in result["answer"]


def test_dispatch_std(meta):
    result = _dispatch("what is the standard deviation of score", meta)
    assert "score" in result["answer"]


def test_dispatch_unique(meta):
    result = _dispatch("how many unique values in gender?", meta)
    assert "gender" in result["answer"]
    assert "2" in result["answer"]


def test_dispatch_value_counts(meta):
    result = _dispatch("show value counts of city", meta)
    assert "city" in result["answer"].lower() or "NYC" in result["answer"]


def test_dispatch_duplicates_none(meta):
    # Our sample_df has no duplicate rows
    result = _dispatch("are there duplicate rows?", meta)
    assert "duplicate" in result["answer"].lower()


def test_dispatch_memory(meta):
    result = _dispatch("how much memory does this dataset use?", meta)
    assert "mb" in result["answer"].lower() or "memory" in result["answer"].lower()


def test_dispatch_requires_pipeline_false(meta):
    result = _dispatch("how many rows", meta)
    assert result["requires_pipeline"] is False


# ── Column extraction ──────────────────────────────────────────────────────────


def test_extract_column_exact_match(meta):
    col = _extract_column("what is the mean of salary in the dataset", meta)
    assert col is not None
    assert col["name"] == "salary"


def test_extract_column_no_match(meta):
    col = _extract_column("tell me something about the weather", meta)
    assert col is None


# ── Hash stability ─────────────────────────────────────────────────────────────


def test_hash_deterministic():
    assert _hash("How many rows?") == _hash("How many rows?")


def test_hash_case_insensitive():
    assert _hash("HOW MANY ROWS") == _hash("how many rows")


def test_hash_length():
    assert len(_hash("test question")) == 16


# ── FastQueryEngine integration (mocked Redis) ────────────────────────────────


@pytest.mark.asyncio
async def test_engine_cache_miss_then_set(meta, sample_df, tmp_path):
    """Engine should build metadata on cache miss and return a valid answer."""
    engine = FastQueryEngine()
    p = tmp_path / "data.csv"
    sample_df.to_csv(p, index=False)

    with (
        patch(
            "services.fast_query_engine.cache.get",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "services.fast_query_engine.cache.set",
            new_callable=AsyncMock,
            return_value=True,
        ),
        patch(
            "services.fast_query_engine.ctx_mgr.get_or_build",
            new_callable=AsyncMock,
            return_value=meta,
        ),
    ):
        result = await engine.answer(
            question="how many rows",
            dataset_id="ds-001",
            job_id="job-001",
            df=sample_df,
            file_path=str(p),
        )

    assert "6" in result["answer"]
    assert result["from_cache"] is False
    assert result["requires_pipeline"] is False


@pytest.mark.asyncio
async def test_engine_returns_cached_result(meta):
    """Engine returns cached result with from_cache=True."""
    engine = FastQueryEngine()
    cached = {
        "answer": "The dataset has **6 rows**.",
        "data": {"rows": 6},
        "from_cache": True,
        "requires_pipeline": False,
    }

    with patch(
        "services.fast_query_engine.cache.get",
        new_callable=AsyncMock,
        return_value=cached,
    ):
        result = await engine.answer(
            question="how many rows",
            dataset_id="ds-001",
            job_id="job-001",
        )

    assert result["from_cache"] is True
    assert result["data"]["rows"] == 6


@pytest.mark.asyncio
async def test_engine_returns_requires_pipeline_when_no_metadata():
    """Engine returns requires_pipeline=True when cache is empty and no df provided."""
    engine = FastQueryEngine()

    with (
        patch(
            "services.fast_query_engine.cache.get",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "services.fast_query_engine.ctx_mgr.get_cached",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        result = await engine.answer(
            question="how many rows",
            dataset_id="ds-missing",
            job_id="job-missing",
        )

    assert result["requires_pipeline"] is True
