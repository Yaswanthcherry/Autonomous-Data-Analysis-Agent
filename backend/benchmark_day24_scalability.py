"""
Day 24 (Track B: Performance Optimization & Scalability) Benchmark Script.

Measures before vs. after latency (P50/P95), peak traced Python memory (`tracemalloc`),
DataFrame downcast footprint, chunked CSV streaming vs. eager loading, concurrent
parallel-subgraph throughput on a 60,000-row CSV, and `_v0 -> _v1` cache invalidation.

Saves results to `<repo_root>/scratch/benchmark_day24_scalability.json`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.memory.analysis_memory import AnalysisMemory  # noqa: E402
from app.observability.metrics import percentile  # noqa: E402
from app.orchestration.checkpointing import MemorySaver  # noqa: E402
from app.orchestration.subgraphs import (  # noqa: E402
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.transformations import (  # noqa: E402
    downcast_dataframe,
    get_dataframe_cache_stats,
    invalidate_dataframe_cache,
    load_csv_chunked_summary,
    load_dataframe,
)
from app.orchestration.workflow import (  # noqa: E402
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)
from services.anomaly_detector import AnomalyDetector  # noqa: E402
from services.data_profiler import DataProfiler  # noqa: E402
from services.dataset_context_manager import DatasetContextManager  # noqa: E402
from services.eda_service import EDAService  # noqa: E402
from services.fast_query_engine import FastQueryEngine  # noqa: E402

SCRATCH_OUTPUT_PATH = REPO_ROOT / "scratch" / "benchmark_day24_scalability.json"


def _build_large_csv(path: Path, rows: int = 60_000) -> None:
    rng = np.random.default_rng(24)
    df = pd.DataFrame(
        {
            "id": np.arange(rows, dtype=np.int64),
            "age": rng.integers(18, 85, size=rows, dtype=np.int64),
            "income": rng.normal(65000.0, 18000.0, size=rows),
            "score": rng.uniform(0.0, 100.0, size=rows),
            "tenure_months": rng.integers(1, 120, size=rows, dtype=np.int64),
            "segment": rng.choice(["enterprise", "smb", "consumer"], size=rows),
            "region": rng.choice(["us", "eu", "apac", "latam"], size=rows),
            "target": rng.choice([0, 1], size=rows),
        }
    )
    # Inject a few NaNs in age for realistic null/cleaning validation
    df.loc[:99, "age"] = np.nan
    df.to_csv(path, index=False)


def _measure_traced(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _curr, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed_ms, round(peak_bytes / 1_048_576, 3)


def run_benchmark(rows: int = 60_000) -> dict[str, Any]:
    invalidate_dataframe_cache(None)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        large_csv = tmp_path / "ds_scale_60k.csv"
        _build_large_csv(large_csv, rows=rows)
        file_mb = round(large_csv.stat().st_size / 1_048_576, 3)

        # 1. Before vs After: 3x disk reads (uncached) vs shared LRU cache + downcast
        def _before_3x_load():
            dfs = [
                load_dataframe(str(large_csv), "csv", use_cache=False) for _ in range(3)
            ]
            return float(sum(d.memory_usage(deep=False).sum() for d in dfs) / 1_048_576)

        invalidate_dataframe_cache(None)

        def _after_3x_cached_downcast():
            dfs = [
                load_dataframe(
                    str(large_csv), "csv", use_cache=True, optimize_dtypes=True
                )
                for _ in range(3)
            ]
            return float(dfs[0].memory_usage(deep=False).sum() / 1_048_576)

        before_df_mb, before_load_ms, before_load_peak_mb = _measure_traced(
            _before_3x_load
        )
        after_df_mb, after_load_ms, after_load_peak_mb = _measure_traced(
            _after_3x_cached_downcast
        )
        raw_single_df = load_dataframe(str(large_csv), "csv", use_cache=False)
        downcast_single_mb = round(
            float(downcast_dataframe(raw_single_df).memory_usage(deep=False).sum())
            / 1_048_576,
            3,
        )
        raw_single_mb = round(
            float(raw_single_df.memory_usage(deep=False).sum()) / 1_048_576, 3
        )
        del raw_single_df

        # 2. Before vs After: Full eager DataProfiler vs Chunked CSV summary
        profiler = DataProfiler()
        _prof_eager, eager_prof_ms, eager_prof_peak_mb = _measure_traced(
            lambda: profiler.profile(
                load_dataframe(str(large_csv), "csv", use_cache=False),
                large_row_threshold=1_000_000,
            )
        )
        chunked_summary, chunked_ms, chunked_peak_mb = _measure_traced(
            lambda: load_csv_chunked_summary(str(large_csv), chunksize=10_000)
        )

        # 3. Before (unbounded) vs After (bounded 50K/20K caps) on Profiler+EDA+Anomaly
        df_shared = load_dataframe(str(large_csv), "csv", use_cache=True)
        eda = EDAService()
        anom = AnomalyDetector()

        def _run_unbounded():
            profiler.profile(df_shared, large_row_threshold=1_000_000)
            eda.analyze(df_shared, large_row_threshold=1_000_000)
            anom.detect(
                df_shared, large_row_threshold=1_000_000, iso_sample_cap=1_000_000
            )

        def _run_bounded():
            profiler.profile(df_shared, large_row_threshold=50_000)
            eda.analyze(df_shared, large_row_threshold=50_000)
            anom.detect(df_shared, large_row_threshold=50_000, iso_sample_cap=20_000)

        _, unbounded_compute_ms, unbounded_peak_mb = _measure_traced(_run_unbounded)
        _, bounded_compute_ms, bounded_peak_mb = _measure_traced(_run_bounded)

        # 4. Concurrent parallel subgraph throughput test (4 concurrent requests)
        from services.ai_service import AIService

        orig_complete = AIService._complete_messages
        AIService._complete_messages = lambda *_a, **_kw: (_ for _ in ()).throw(
            ConnectionError("offline_benchmark_stub")
        )
        try:
            toolkit = ParallelAnalysisToolkit()
            latencies_ms: list[float] = []
            t_batch_start = time.perf_counter()

            def _run_one(idx: int) -> dict[str, Any]:
                t0 = time.perf_counter()
                res = run_parallel_analysis_subgraph(
                    dataset_id="ds_scale_60k",
                    file_path=str(large_csv),
                    file_type="csv",
                    dataset_version=0,
                    session_id=f"bench24_{idx}",
                    toolkit=toolkit,
                )
                latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                return res

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                subgraph_outputs = list(pool.map(_run_one, range(4)))
        finally:
            AIService._complete_messages = orig_complete

        total_batch_s = max(0.001, time.perf_counter() - t_batch_start)
        throughput_rps = round(len(subgraph_outputs) / total_batch_s, 3)

        # 5. Version-scoped cache population & `_v0 -> _v1` HITL invalidation check
        async def _verify_cache_and_invalidation() -> dict[str, Any]:
            ctx = DatasetContextManager()
            DatasetContextManager.invalidate_local("ds_scale_60k")
            FastQueryEngine.invalidate_local()
            fq = FastQueryEngine()
            r0 = await fq.answer(
                "how many rows",
                dataset_id="ds_scale_60k",
                job_id="job_scale",
                df=df_shared,
                file_path=str(large_csv),
                dataset_version=0,
            )
            r0_hit = await fq.answer(
                "how many rows",
                dataset_id="ds_scale_60k",
                job_id="job_scale",
                dataset_version=0,
            )
            v0_cached_before = await ctx.get_cached("ds_scale_60k", dataset_version=0)
            return {
                "first_answer_from_cache": r0["from_cache"],
                "repeat_answer_from_cache": r0_hit["from_cache"],
                "v0_cached_before_hitl": v0_cached_before is not None,
            }

        cache_probe = asyncio.run(_verify_cache_and_invalidation())

        # Trigger HITL cleaning on a smaller slice so invalidation `_v0 -> _v1` runs fast
        hitl_csv = tmp_path / "ds_scale_hitl.csv"
        df_shared.head(500).to_csv(hitl_csv, index=False)
        DatasetContextManager.set_local_cached(
            "ds_scale_hitl",
            {"rows": 500, "cols": 8},
            dataset_version=0,
        )
        runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(),
            checkpointer=MemorySaver(),
        )
        paused = run_workflow_turn(
            session_id="day24_hitl_sess",
            question="Drop rows with missing values",
            dataset_id="ds_scale_hitl",
            file_path=str(hitl_csv),
            runner=runner,
        )
        resumed = resume_workflow_turn(
            thread_id=paused["thread_id"],
            decision="approved",
            runner=runner,
        )
        v0_after = asyncio.run(
            DatasetContextManager().get_cached("ds_scale_hitl", dataset_version=0)
        )
        v1_after = asyncio.run(
            DatasetContextManager().get_cached("ds_scale_hitl", dataset_version=1)
        )

        cache_stats = get_dataframe_cache_stats()

    report = {
        "dataset_rows": rows,
        "dataset_file_mb": file_mb,
        "dataframe_downcast": {
            "raw_memory_mb": raw_single_mb,
            "downcast_memory_mb": downcast_single_mb,
            "memory_saved_pct": round(
                ((raw_single_mb - downcast_single_mb) / max(raw_single_mb, 0.001))
                * 100.0,
                2,
            ),
        },
        "repeated_3x_load": {
            "before_uncached_ms": before_load_ms,
            "before_total_df_mb": round(before_df_mb, 3),
            "before_peak_tracemalloc_mb": before_load_peak_mb,
            "after_cached_downcast_ms": after_load_ms,
            "after_single_df_mb": round(after_df_mb, 3),
            "after_peak_tracemalloc_mb": after_load_peak_mb,
            "speedup_x": round(before_load_ms / max(after_load_ms, 0.1), 2),
        },
        "chunked_vs_eager_profile": {
            "before_eager_ms": eager_prof_ms,
            "before_eager_peak_tracemalloc_mb": eager_prof_peak_mb,
            "after_chunked_ms": chunked_ms,
            "after_chunked_peak_tracemalloc_mb": chunked_peak_mb,
            "chunked_rows_verified": chunked_summary["rows"],
            "chunks_processed": chunked_summary["chunks_processed"],
            "peak_memory_reduction_pct": round(
                (
                    (eager_prof_peak_mb - chunked_peak_mb)
                    / max(eager_prof_peak_mb, 0.001)
                )
                * 100.0,
                2,
            ),
        },
        "bounded_analytics_compute": {
            "before_unbounded_ms": unbounded_compute_ms,
            "before_unbounded_peak_mb": unbounded_peak_mb,
            "after_bounded_ms": bounded_compute_ms,
            "after_bounded_peak_mb": bounded_peak_mb,
            "speedup_x": round(unbounded_compute_ms / max(bounded_compute_ms, 0.1), 2),
        },
        "concurrent_parallel_subgraph": {
            "concurrency": 4,
            "requests": len(subgraph_outputs),
            "all_completed": all(
                r.get("coordination_status") in ("complete", "conflict_flagged")
                and (r.get("data") or {}).get("profile") is not None
                and (r.get("data") or {}).get("eda") is not None
                and (r.get("data") or {}).get("anomalies") is not None
                for r in subgraph_outputs
            ),
            "p50_ms": round(percentile(latencies_ms, 50.0), 2),
            "p95_ms": round(percentile(latencies_ms, 95.0), 2),
            "throughput_rps": throughput_rps,
            "df_cache_stats": cache_stats,
        },
        "cache_invalidation_check": {
            **cache_probe,
            "hitl_resumed_status": resumed["status"],
            "hitl_resumed_version": resumed["dataset_version"],
            "v0_evicted_after_hitl": v0_after is None,
            "v1_warmed_after_hitl": v1_after is not None and v1_after["rows"] < 500,
        },
    }

    SCRATCH_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
