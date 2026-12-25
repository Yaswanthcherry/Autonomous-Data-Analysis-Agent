"""
Day 19 (Track B: Production LLMOps & Observability) Benchmark Script.

Runs instrumented parallel analysis, partial-failure, and HITL approve/resume
traces against an isolated temporary JSONL log, aggregates rolling P50/P95/P99
latency, token/cost telemetry, tool success rates, and `parse_mode` breakdown,
and saves results to `<repo_root>/scratch/benchmark_day19_analytics_ops.json`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from langgraph.checkpoint.memory import MemorySaver

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.memory.analysis_memory import AnalysisMemory  # noqa: E402
from app.observability.metrics import compute_llmops_metrics  # noqa: E402
from app.observability.tracer import (  # noqa: E402
    AnalyticsRequestTracer,
    estimate_cost_usd,
)
from app.orchestration.subgraphs import (  # noqa: E402
    ParallelAnalysisToolkit,
    run_parallel_analysis_subgraph,
)
from app.orchestration.workflow import (  # noqa: E402
    AnalysisWorkflowRunner,
    resume_workflow_turn,
    run_workflow_turn,
)


def _create_sample_csv(tmp_dir: Path) -> Path:
    np.random.seed(19)
    n = 36
    df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n)],
            "Age": [24.0 + (i % 15) for i in range(n - 2)] + [None, 128.0],
            "Fare": [round(15.0 + i * 1.4, 2) for i in range(n)],
            "Survived": [1 if i % 2 == 0 else 0 for i in range(n)],
        }
    )
    csv_path = tmp_dir / "titanic_day19_ops.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def run_benchmark() -> dict:
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        csv_path = _create_sample_csv(tmp_dir)
        log_path = tmp_dir / "analytics_llmops_bench.jsonl"
        tracer = AnalyticsRequestTracer(log_path=log_path)

        # 1. Two full parallel runs (complete)
        toolkit_ok = ParallelAnalysisToolkit(tracer=tracer)
        for idx in range(2):
            run_parallel_analysis_subgraph(
                session_id=f"bench-obs-ok-{idx}",
                dataset_id="ds_day19",
                file_path=str(csv_path),
                dataset_version=0,
                toolkit=toolkit_ok,
                checkpointer=MemorySaver(),
                tracer=tracer,
            )

        # 2. One partial-failure parallel run (EDA fails)
        class _BrokenEDA:
            def analyze(self, df):
                raise RuntimeError("Simulated EDA failure for LLMOps error rate")

        toolkit_err = ParallelAnalysisToolkit(eda_service=_BrokenEDA(), tracer=tracer)
        run_parallel_analysis_subgraph(
            session_id="bench-obs-partial",
            dataset_id="ds_day19",
            file_path=str(csv_path),
            dataset_version=0,
            toolkit=toolkit_err,
            checkpointer=MemorySaver(),
            tracer=tracer,
        )

        # 3. One HITL interrupt + approval resume (creating v1 copy)
        runner = AnalysisWorkflowRunner(
            memory=AnalysisMemory(),
            checkpointer=MemorySaver(),
            toolkit=toolkit_ok,
            tracer=tracer,
        )
        paused = run_workflow_turn(
            session_id="bench-obs-hitl",
            question="Drop rows with missing Age",
            dataset_id="ds_day19",
            file_path=str(csv_path),
            file_type="csv",
            user_id="bench-user",
            runner=runner,
        )
        resumed = resume_workflow_turn(
            thread_id=paused["thread_id"],
            decision="approved",
            user_id="bench-user",
            runner=runner,
        )

        # 4. One simulated LLM structured synthesis span (with token/cost tracking)
        tracer.emit_span(
            {
                "request_id": "bench-llm-span-1",
                "trace_id": "tr-llm-1",
                "span_id": "sp-llm-1",
                "session_id": "bench-llm",
                "dataset_id": "ds_day19",
                "dataset_version": "v1",
                "prompt_version": "day19.v1",
                "model": "openai/gpt-oss-120b",
                "span_name": "insight_synthesis",
                "duration_ms": 142.5,
                "input_tokens": 480,
                "output_tokens": 160,
                "estimated_cost_usd": estimate_cost_usd(
                    "openai/gpt-oss-120b", 480, 160
                ),
                "tool_status": "ok",
                "parse_mode": "llm_structured",
            }
        )

        traces = tracer.read_traces(limit=500)
        metrics = compute_llmops_metrics(traces)

    report = {
        "benchmark": "Day 19 — Production LLMOps & Observability",
        "metrics": metrics,
        "hitl_resumed_version": resumed.get("dataset_version"),
        "span_names_observed": sorted({t["span_name"] for t in traces}),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    out_path = REPO_ROOT / "scratch" / "benchmark_day19_analytics_ops.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
