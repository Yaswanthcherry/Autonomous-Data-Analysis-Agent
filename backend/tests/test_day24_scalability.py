"""
Day 24 (Track B: Performance Optimization & Scalability) Automated Test Suite.

Covers:
  1. Thread-safe bounded LRU DataFrame loader cache + mtime invalidation + CoW safety
  2. Lossless integer/float downcasting (`downcast_dataframe`) & memory savings
  3. Chunked CSV streaming summary (`load_csv_chunked_summary`) matching full stats
  4. Version-scoped Redis/local LRU metadata & query cache + `_v0 -> _v1` HITL invalidation
  5. Bounded large-dataset fast paths (`DataProfiler`, `EDAService`, `AnomalyDetector`)
  6. Day 24 scalability benchmark execution on 60K rows saving scratch artifact JSON
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from app.memory.analysis_memory import AnalysisMemory
from app.orchestration.checkpointing import MemorySaver
from app.orchestration.transformations import (
    downcast_dataframe,
    get_dataframe_cache_stats,
    invalidate_dataframe_cache,
    load_csv_chunked_summary,
    load_dataframe,
)
from app.orchestration.workflow import (
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from benchmark_day24_scalability import SCRATCH_OUTPUT_PATH, run_benchmark
from services.anomaly_detector import AnomalyDetector
from services.data_profiler import DataProfiler
from services.dataset_context_manager import DatasetContextManager
from services.eda_service import EDAService
from services.fast_query_engine import FastQueryEngine
from services.redis_cache import RedisCache


def test_dataframe_lru_cache_hit_cow_isolation_and_mtime_invalidation(tmp_path: Path):
    invalidate_dataframe_cache(None)
    csv_path = tmp_path / "cached.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": [10.0, 20.0, 30.0]}).to_csv(
        csv_path, index=False
    )

    stats_before = get_dataframe_cache_stats()
    df1 = load_dataframe(str(csv_path), "csv")
    df2 = load_dataframe(str(csv_path), "csv")
    stats_after = get_dataframe_cache_stats()

    assert stats_after["misses"] == stats_before["misses"] + 1
    assert stats_after["hits"] == stats_before["hits"] + 1

    # Pandas CoW / shallow copy keeps cached entry uncorrupted when caller mutates df1
    df1["extra"] = 99
    df3 = load_dataframe(str(csv_path), "csv")
    assert "extra" not in df3.columns
    assert list(df2.columns) == ["a", "b"]

    # Modifying file content / mtime automatically busts fingerprint cache
    time.sleep(0.02)
    pd.DataFrame({"a": [1, 2, 3, 4], "b": [10.0, 20.0, 30.0, 40.0]}).to_csv(
        csv_path, index=False
    )
    df4 = load_dataframe(str(csv_path), "csv")
    assert len(df4) == 4


def test_downcast_and_chunked_csv_summary_accuracy(tmp_path: Path):
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "id": np.arange(1200, dtype=np.int64),
            "val": rng.normal(50.0, 12.5, size=1200),
            "cat": rng.choice(["alpha", "beta", "gamma"], size=1200),
        }
    )
    df.loc[0:9, "val"] = np.nan
    csv_path = tmp_path / "chunk_test.csv"
    df.to_csv(csv_path, index=False)

    downcasted = downcast_dataframe(df)
    assert downcasted.memory_usage(deep=False).sum() < df.memory_usage(deep=False).sum()
    assert len(downcasted) == 1200

    summary = load_csv_chunked_summary(str(csv_path), chunksize=250)
    assert summary["rows"] == 1200
    assert summary["cols"] == 3
    assert summary["chunks_processed"] == 5

    by_col = {c["name"]: c for c in summary["columns"]}
    assert by_col["val"]["null_count"] == 10
    assert by_col["val"]["mean"] == pytest.approx(float(df["val"].mean()), abs=1e-4)
    assert by_col["val"]["std"] == pytest.approx(float(df["val"].std()), abs=1e-4)
    assert by_col["val"]["min"] == pytest.approx(float(df["val"].min()), abs=1e-4)
    assert by_col["val"]["max"] == pytest.approx(float(df["val"].max()), abs=1e-4)
    assert sum(by_col["cat"]["top_values"].values()) == 1200


@pytest.mark.asyncio
async def test_version_scoped_cache_and_hitl_invalidation(tmp_path: Path):
    assert RedisCache.dataset_meta_key("ds-x") == "ds:meta:ds-x"
    assert RedisCache.dataset_meta_key("ds-x", 2) == "ds:meta:ds-x:v2"
    assert RedisCache.query_result_key("j1", "h1") == "qr:j1:h1"
    assert RedisCache.query_result_key("j1", "h1", 2) == "qr:j1:v2:h1"

    DatasetContextManager.invalidate_local("ds_vtest")
    FastQueryEngine.invalidate_local("job_vtest")

    csv_path = tmp_path / "ds_vtest.csv"
    pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4],
            "Age": [20.0, None, 30.0, 40.0],
        }
    ).to_csv(csv_path, index=False)

    df_v0 = pd.read_csv(csv_path)
    fq = FastQueryEngine()
    r1 = await fq.answer(
        "how many rows",
        dataset_id="ds_vtest",
        job_id="job_vtest",
        df=df_v0,
        file_path=str(csv_path),
        dataset_version=0,
    )
    assert r1["from_cache"] is False
    assert "4" in r1["answer"]

    # Local LRU fallback hits cleanly even without Redis
    r2 = await fq.answer(
        "how many rows",
        dataset_id="ds_vtest",
        job_id="job_vtest",
        dataset_version=0,
    )
    assert r2["from_cache"] is True
    assert "4" in r2["answer"]

    # Approved HITL _v1 creation evicts v0 metadata and warms v1 metadata
    runner = AnalysisWorkflowRunner(
        memory=AnalysisMemory(),
        checkpointer=MemorySaver(),
    )
    paused = run_workflow_turn(
        session_id="day24_cache_sess",
        question="Drop rows with missing values",
        dataset_id="ds_vtest",
        file_path=str(csv_path),
        runner=runner,
    )
    assert paused["status"] == "pending_approval"
    resumed = resume_workflow_turn(
        thread_id=paused["thread_id"],
        decision="approved",
        runner=runner,
    )
    assert resumed["status"] == "completed"
    assert resumed["dataset_version"] == 1

    ctx = DatasetContextManager()
    assert await ctx.get_cached("ds_vtest", dataset_version=0) is None
    v1_meta = await ctx.get_cached("ds_vtest", dataset_version=1)
    assert v1_meta is not None and v1_meta["rows"] == 3


def test_bounded_large_dataset_paths_and_benchmark():
    rng = np.random.default_rng(99)
    big_df = pd.DataFrame(
        {
            "x": rng.normal(0.0, 1.0, size=600),
            "income": rng.normal(10.0, 2.0, size=600),
            "target": rng.choice([0, 1], size=600),
        }
    )
    prof = DataProfiler().profile(big_df, large_row_threshold=200)
    assert prof["shape"]["rows"] == 600
    assert prof["sampled_for_heavy_stats"] is True

    eda = EDAService().analyze(big_df, large_row_threshold=200)
    assert eda["task_type"] == "classification"

    anom = AnomalyDetector().detect(big_df, large_row_threshold=200, iso_sample_cap=150)
    assert anom["isolation_forest"]["sampled"] is True

    report = run_benchmark(rows=60_000)
    assert SCRATCH_OUTPUT_PATH.exists()
    assert report["dataset_rows"] == 60_000
    assert report["concurrent_parallel_subgraph"]["all_completed"] is True
    assert report["cache_invalidation_check"]["v0_evicted_after_hitl"] is True
    assert report["cache_invalidation_check"]["v1_warmed_after_hitl"] is True
    assert report["chunked_vs_eager_profile"]["chunked_rows_verified"] == 60_000
