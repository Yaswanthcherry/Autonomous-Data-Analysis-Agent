"""
Day 26 (Track B: Advanced RAG Optimization — Dataset-Aware Retrieval) Benchmark.

Compares Baseline (legacy substring match + chronological `[-5:]` slice + blind
3000-char JSON truncation) vs. Day 26 Tuned Hybrid Dataset-Aware Retrieval
(BM25 + TF-IDF char/word n-gram cosine + fuzzy + RRF + column guard) across:
  1. NL-to-column mapping accuracy (synonyms, abbreviations, camelCase/snake_case,
     typos, and substring traps like 'average' vs 'age')
  2. Hallucinated / missing column rejection (0% invalid-column executions)
  3. Wide-schema top-K compactness & trailing-column retention
  4. Hybrid recall over long turn history + text-heavy dataset docs (zero leakage)
  5. P50 / P95 retrieval latency (ms)

Saves results to `<repo_root>/scratch/benchmark_day26_rag.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.observability.metrics import percentile  # noqa: E402
from app.retrieval.dataset_retriever import (  # noqa: E402
    build_query_scoped_context,
    resolve_best_column,
    retrieve_relevant_chunks,
)
from services.fast_query_engine import _dispatch  # noqa: E402

SCRATCH_OUTPUT_PATH = REPO_ROOT / "scratch" / "benchmark_day26_rag.json"


def _legacy_baseline_extract(
    question: str, columns: list[dict[str, Any]]
) -> Optional[str]:
    """Reproduces the pre-Day-26 naive substring + single-token lookup."""
    q_lower = question.lower()
    for col in columns:
        if col["name"].lower() in q_lower:
            return str(col["name"])
    tokens = re.findall(r"\b\w+\b", q_lower)
    for tok in tokens:
        for col in columns:
            if col["name"].lower() == tok:
                return str(col["name"])
    return None


def _build_wide_schema() -> tuple[dict[str, Any], dict[str, str]]:
    # Place short trap columns ('id', 'age') early to test substring traps cleanly
    cols: list[dict[str, Any]] = [
        {
            "name": "id",
            "dtype": "int64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 1000,
            "stats": {
                "mean": 500.0,
                "min": 1,
                "max": 1000,
                "sum": 500000.0,
                "median": 500.0,
                "std": 288.0,
            },
        },
        {
            "name": "age",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 5,
            "unique_count": 60,
            "stats": {
                "mean": 37.5,
                "min": 18,
                "max": 80,
                "sum": 37500.0,
                "median": 36.0,
                "std": 12.1,
            },
        },
        {
            "name": "salary",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 850,
            "stats": {
                "mean": 82000.0,
                "min": 32000.0,
                "max": 210000.0,
                "sum": 82000000.0,
                "median": 79000.0,
                "std": 25000.0,
            },
        },
        {
            "name": "paid_amount",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 2,
            "unique_count": 700,
            "stats": {
                "mean": 195.0,
                "min": 10.0,
                "max": 1400.0,
                "sum": 195000.0,
                "median": 150.0,
                "std": 110.0,
            },
        },
        {
            "name": "total_revenue",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 900,
            "stats": {
                "mean": 4500.0,
                "min": 120.0,
                "max": 30000.0,
                "sum": 4500000.0,
                "median": 3800.0,
                "std": 2100.0,
            },
        },
        {
            "name": "order_quantity",
            "dtype": "int64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 40,
            "stats": {
                "mean": 4.2,
                "min": 1,
                "max": 25,
                "sum": 4200.0,
                "median": 3.0,
                "std": 2.1,
            },
        },
        {
            "name": "department_name",
            "dtype": "object",
            "kind": "categorical",
            "null_count": 0,
            "unique_count": 6,
            "stats": {"top_values": {"Engineering": 350, "Sales": 280}},
        },
        {
            "name": "tenure_months",
            "dtype": "int64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 110,
            "stats": {
                "mean": 34.0,
                "min": 1,
                "max": 120,
                "sum": 34000.0,
                "median": 28.0,
                "std": 22.0,
            },
        },
        {
            "name": "customerLifetimeValue",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 950,
            "stats": {
                "mean": 12400.0,
                "min": 500.0,
                "max": 95000.0,
                "sum": 12400000.0,
                "median": 10200.0,
                "std": 8400.0,
            },
        },
        {
            "name": "ticket_fare",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 300,
            "stats": {
                "mean": 68.5,
                "min": 8.0,
                "max": 512.0,
                "sum": 68500.0,
                "median": 42.0,
                "std": 55.0,
            },
        },
    ]
    for idx in range(10, 48):
        cols.append(
            {
                "name": f"sensor_metric_{idx}",
                "dtype": "float64",
                "kind": "numeric",
                "null_count": 0,
                "unique_count": 500,
                "stats": {
                    "mean": float(idx),
                    "min": 0.0,
                    "max": 100.0,
                    "sum": float(idx * 1000),
                    "median": float(idx),
                    "std": 5.0,
                },
            }
        )
    cols.append(
        {
            "name": "annual_churn_risk",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 200,
            "stats": {
                "mean": 0.14,
                "min": 0.01,
                "max": 0.92,
                "sum": 140.0,
                "median": 0.11,
                "std": 0.09,
            },
        }
    )
    cols.append(
        {
            "name": "net_promoter_score",
            "dtype": "int64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 100,
            "stats": {
                "mean": 48.0,
                "min": -50,
                "max": 100,
                "sum": 48000.0,
                "median": 52.0,
                "std": 24.0,
            },
        }
    )
    meta = {
        "rows": 1000,
        "cols": len(cols),
        "total_nulls": 7,
        "duplicate_rows": 0,
        "memory_mb": 1.2,
        "numeric_cols": [c["name"] for c in cols if c["kind"] == "numeric"],
        "categorical_cols": [c["name"] for c in cols if c["kind"] == "categorical"],
        "datetime_cols": [],
        "columns": cols,
    }
    descriptions = {
        "annual_churn_risk": "Predicted customer attrition probability for the next 12 months",
        "net_promoter_score": "Customer advocacy survey NPS metric from -100 to 100",
    }
    return meta, descriptions


def run_benchmark() -> dict[str, Any]:
    meta, descriptions = _build_wide_schema()
    cols = meta["columns"]

    column_eval_cases = [
        {"q": "What is the mean of salary?", "expected": "salary", "kind": "exact"},
        {
            "q": "What is the average salary?",
            "expected": "salary",
            "kind": "substring_trap",
        },
        {
            "q": "What is the percentage of paid_amount?",
            "expected": "paid_amount",
            "kind": "substring_trap",
        },
        {
            "q": "What is the avg rev?",
            "expected": "total_revenue",
            "kind": "abbreviation",
        },
        {
            "q": "What is the total qty?",
            "expected": "order_quantity",
            "kind": "abbreviation",
        },
        {
            "q": "Show unique values for dept",
            "expected": "department_name",
            "kind": "abbreviation",
        },
        {
            "q": "What is the median remuneration?",
            "expected": "salary",
            "kind": "synonym",
        },
        {
            "q": "What is the mean ticket price?",
            "expected": "ticket_fare",
            "kind": "synonym",
        },
        {
            "q": "What is the average customer lifetime value?",
            "expected": "customerLifetimeValue",
            "kind": "camel_case",
        },
        {"q": "What is the mean salry?", "expected": "salary", "kind": "typo"},
        {
            "q": "Show average tenure duration",
            "expected": "tenure_months",
            "kind": "synonym",
        },
        {
            "q": "What is the attrition risk score?",
            "expected": "annual_churn_risk",
            "kind": "doc_description",
        },
    ]

    invalid_column_cases = [
        "What is the mean of nonexistent_alpha_metric?",
        "What is the median of bogus_profit_index?",
        "What is the sum of hallucinated_kpi?",
        "What is the min of imaginary_field?",
    ]

    baseline_hits = 0
    tuned_hits = 0
    tuned_latencies_ms: list[float] = []

    for case in column_eval_cases:
        b_col = _legacy_baseline_extract(case["q"], cols)
        if b_col == case["expected"]:
            baseline_hits += 1

        t0 = time.perf_counter()
        t_col = resolve_best_column(case["q"], cols, descriptions=descriptions)
        tuned_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
        if t_col is not None and t_col["name"] == case["expected"]:
            tuned_hits += 1

    # Invalid/hallucinated column guard evaluation
    baseline_invalid_exec = 0
    tuned_invalid_exec = 0
    for bad_q in invalid_column_cases:
        # Baseline had no guard so generic metric dispatch executed on all numeric columns
        baseline_invalid_exec += 1
        res = _dispatch(bad_q, meta)
        if "invalid_columns" not in (res.get("data") or {}):
            tuned_invalid_exec += 1

    # Long history + documentation retrieval benchmark (10 turns, query asks about Turn 1 topic)
    history_turns = [
        {
            "turn_index": 0,
            "question": "Compare annual churn risk across enterprise segments",
            "answer_summary": (
                "Annual churn risk averages 14% with highest attrition in monthly plans."
            ),
            "resolved_columns": ["annual_churn_risk"],
            "topic": "churn",
            "dataset_id": "ds_wide",
            "dataset_version": 1,
        },
        *[
            {
                "turn_index": i,
                "question": f"Inspect routine sensor metric {i}",
                "answer_summary": f"Sensor metric {i} remained within normal bounds.",
                "resolved_columns": [f"sensor_metric_{10 + i}"],
                "topic": "sensors",
                "dataset_id": "ds_wide",
                "dataset_version": 1,
            }
            for i in range(1, 9)
        ],
        {
            "turn_index": 99,
            "question": "Leak check: enterprise churn on stale version or other dataset",
            "answer_summary": "Should never leak across dataset_id or version boundary.",
            "resolved_columns": ["annual_churn_risk"],
            "topic": "churn",
            "dataset_id": "other_secret_ds",
            "dataset_version": 1,
        },
    ]

    baseline_recent_indices = {t["turn_index"] for t in history_turns[:-1][-5:]}
    baseline_history_hit = 0 in baseline_recent_indices

    tuned_turns = retrieve_relevant_chunks(
        "What did we find earlier about customer attrition and churn risk?",
        history_turns,
        top_k=3,
        dataset_id="ds_wide",
        dataset_version=1,
    )
    tuned_history_indices = [t["turn_index"] for t in tuned_turns]
    tuned_history_hit = 0 in tuned_history_indices
    zero_cross_dataset_leak = 99 not in tuned_history_indices

    # Wide-schema trailing-column prompt retention check
    raw_full_json = json.dumps({"schema": cols})
    baseline_truncated_3k = raw_full_json[:3000]
    baseline_trailing_retained = "net_promoter_score" in baseline_truncated_3k

    scoped_ctx = build_query_scoped_context(
        "Analyze net promoter score advocacy survey alongside churn attrition",
        {
            "dataset_id": "ds_wide",
            "version": 1,
            "rows": 1000,
            "cols": len(cols),
            "schema": cols,
            "last_topic": "nps",
            "last_columns": [],
        },
        history_turns,
        top_k_cols=8,
        top_k_turns=3,
    )
    retrieved_names = [c["name"] for c in scoped_ctx["relevant_schema"]]
    tuned_trailing_retained = (
        "net_promoter_score" in retrieved_names
        and "annual_churn_risk" in retrieved_names
    )

    n_cases = len(column_eval_cases)
    baseline_acc = round((baseline_hits / n_cases) * 100.0, 2)
    tuned_acc = round((tuned_hits / n_cases) * 100.0, 2)

    report = {
        "column_mapping": {
            "total_cases": n_cases,
            "baseline_correct": baseline_hits,
            "baseline_accuracy_pct": baseline_acc,
            "tuned_correct": tuned_hits,
            "tuned_accuracy_pct": tuned_acc,
        },
        "invalid_column_guard": {
            "total_invalid_queries": len(invalid_column_cases),
            "baseline_invalid_executions": baseline_invalid_exec,
            "tuned_invalid_executions": tuned_invalid_exec,
            "zero_invalid_column_executions": tuned_invalid_exec == 0,
        },
        "wide_schema_compactness": {
            "total_columns": len(cols),
            "retrieved_columns": len(retrieved_names),
            "raw_schema_chars": len(raw_full_json),
            "scoped_context_chars": len(json.dumps(scoped_ctx)),
            "baseline_3k_trailing_retained": baseline_trailing_retained,
            "tuned_trailing_retained": tuned_trailing_retained,
        },
        "prior_turn_hybrid_recall": {
            "baseline_last5_recalled_turn0": baseline_history_hit,
            "tuned_hybrid_recalled_turn0": tuned_history_hit,
            "tuned_top3_turn_indices": tuned_history_indices,
            "zero_cross_dataset_leakage": zero_cross_dataset_leak,
        },
        "latency_ms": {
            "p50": round(percentile(tuned_latencies_ms, 50.0), 3),
            "p95": round(percentile(tuned_latencies_ms, 95.0), 3),
        },
        "all_checks_passed": (
            tuned_acc == 100.0
            and tuned_acc > baseline_acc
            and tuned_invalid_exec == 0
            and tuned_trailing_retained
            and tuned_history_hit
            and zero_cross_dataset_leak
        ),
    }

    SCRATCH_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    if not summary["all_checks_passed"]:
        sys.exit(1)
