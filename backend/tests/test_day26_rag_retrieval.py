"""
Day 26 (Track B: Advanced RAG Optimization — Dataset-Aware Retrieval) Tests.

Covers:
  1. Hybrid BM25 + TF-IDF cosine + fuzzy RRF column resolution (exact, synonyms,
     abbreviations, camelCase/snake_case, typos, and substring-trap immunity)
  2. Strict pre-execution column validation rejecting hallucinated/unknown column names
  3. Relevance-ranked schema slices + prior turn / doc chunk retrieval scoped strictly
     by `dataset_id` and `dataset_version` (zero raw rows & zero cross-dataset leaks)
  4. Integration with `AnalysisMemory`, `FastQueryEngine`, and `AIService.answer_question`
  5. Day 26 comparison benchmark execution saving `scratch/benchmark_day26_rag.json`
"""

from __future__ import annotations

import json

import pytest

from app.memory.analysis_memory import AnalysisMemory
from app.retrieval.dataset_retriever import (
    resolve_best_column,
    retrieve_relevant_chunks,
    retrieve_relevant_schema,
    validate_or_resolve_columns,
)
from benchmark_day26_rag import SCRATCH_OUTPUT_PATH, run_benchmark
from services.ai_service import AIService
from services.fast_query_engine import _dispatch


def _sample_meta() -> dict:
    cols = [
        {
            "name": "id",
            "dtype": "int64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 100,
            "stats": {
                "mean": 50.5,
                "min": 1,
                "max": 100,
                "sum": 5050.0,
                "median": 50.5,
                "std": 29.0,
            },
        },
        {
            "name": "age",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 2,
            "unique_count": 45,
            "stats": {
                "mean": 34.0,
                "min": 18,
                "max": 75,
                "sum": 3400.0,
                "median": 33.0,
                "std": 11.0,
            },
        },
        {
            "name": "salary",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 90,
            "stats": {
                "mean": 78500.0,
                "min": 35000,
                "max": 160000,
                "sum": 7850000.0,
                "median": 75000.0,
                "std": 22000.0,
            },
        },
        {
            "name": "total_revenue",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 95,
            "stats": {
                "mean": 2400.0,
                "min": 100,
                "max": 15000,
                "sum": 240000.0,
                "median": 2100.0,
                "std": 1400.0,
            },
        },
        {
            "name": "department_name",
            "dtype": "object",
            "kind": "categorical",
            "null_count": 0,
            "unique_count": 4,
            "stats": {"top_values": {"Engineering": 40, "Sales": 30}},
        },
        {
            "name": "customerLifetimeValue",
            "dtype": "float64",
            "kind": "numeric",
            "null_count": 0,
            "unique_count": 98,
            "stats": {
                "mean": 11200.0,
                "min": 500,
                "max": 50000,
                "sum": 1120000.0,
                "median": 9800.0,
                "std": 7500.0,
            },
        },
    ]
    return {
        "rows": 100,
        "cols": len(cols),
        "total_nulls": 2,
        "duplicate_rows": 0,
        "memory_mb": 0.12,
        "numeric_cols": [c["name"] for c in cols if c["kind"] == "numeric"],
        "categorical_cols": ["department_name"],
        "datetime_cols": [],
        "columns": cols,
    }


def test_hybrid_column_mapping_and_substring_trap_fix():
    meta = _sample_meta()
    cols = meta["columns"]

    # Substring trap: 'age' is earlier than 'salary', but 'average' must NOT match 'age'
    res = _dispatch("What is the average salary?", meta)
    assert res["data"]["column"] == "salary"
    assert res["data"]["mean"] == pytest.approx(78500.0)

    # Synonym, abbreviation, camelCase & typo resolution
    assert resolve_best_column("mean remuneration", cols)["name"] == "salary"
    assert resolve_best_column("total rev", cols)["name"] == "total_revenue"
    assert (
        resolve_best_column("value counts of dept", cols)["name"] == "department_name"
    )
    assert (
        resolve_best_column("mean customer lifetime value", cols)["name"]
        == "customerLifetimeValue"
    )
    assert resolve_best_column("What is the mean salry?", cols)["name"] == "salary"


def test_invalid_hallucinated_column_rejected_before_pandas():
    meta = _sample_meta()
    cols = meta["columns"]

    resolution = validate_or_resolve_columns(
        "What is the mean of nonexistent_alpha_metric?", cols
    )
    assert resolution.is_valid is False
    assert "nonexistent_alpha_metric" in resolution.explicit_unknown_terms
    assert len(resolution.suggestions) >= 1

    # _dispatch refuses calculation and surfaces closest valid columns instead of averaging all
    res = _dispatch("What is the mean of nonexistent_alpha_metric?", meta)
    assert "invalid_columns" in res["data"]
    assert "nonexistent_alpha_metric" in res["data"]["invalid_columns"]
    assert "means" not in res["data"]

    # Generic aggregate without missing column name still works
    all_means = _dispatch("What is the mean of all columns?", meta)
    assert "means" in all_means["data"]


def test_scoped_chunk_and_schema_retrieval_isolation():
    chunks = [
        {
            "title": "Churn KPI definition",
            "text": "Annual attrition rate calculated from cancelled subscriptions.",
            "dataset_id": "ds_main",
            "dataset_version": 1,
        },
        {
            "title": "Stale v0 note",
            "text": "Outdated churn note before column cleanup.",
            "dataset_id": "ds_main",
            "dataset_version": 0,
        },
        {
            "title": "Other tenant secret",
            "text": "Confidential churn benchmark from another dataset.",
            "dataset_id": "ds_other",
            "dataset_version": 1,
        },
        {
            "title": "Raw leak trap",
            "text": "Should never pass raw_rows.",
            "raw_rows": [{"a": 1}],
            "dataset_id": "ds_main",
            "dataset_version": 1,
        },
    ]

    hits = retrieve_relevant_chunks(
        "attrition rate",
        chunks,
        top_k=5,
        dataset_id="ds_main",
        dataset_version=1,
    )
    assert len(hits) == 1
    assert hits[0]["title"] == "Churn KPI definition"

    # Wide schema retrieval returns relevant top-K slice
    wide_cols = _sample_meta()["columns"] + [
        {"name": f"extra_col_{i}", "dtype": "float64", "kind": "numeric"}
        for i in range(40)
    ]
    top_cols = retrieve_relevant_schema(
        "employee remuneration stats", wide_cols, top_k=5
    )
    assert len(top_cols) == 5
    assert top_cols[0]["name"] == "salary"


def test_analysis_memory_hybrid_turns_and_aiservice_scoped_context(
    monkeypatch: pytest.MonkeyPatch,
):
    mem = AnalysisMemory()
    meta = _sample_meta()
    mem.set_active_dataset(
        session_id="day26_sess",
        dataset_id="ds_hr",
        file_path="/tmp/ds_hr.csv",
        schema_metadata=meta,
        user_id="u1",
    )
    mem.record_turn(
        session_id="day26_sess",
        question="Analyze remuneration distribution",
        answer="Mean salary is 78,500 across 100 employees.",
        route="FAST_QUERY",
        resolved_columns=["salary"],
        topic="compensation",
        user_id="u1",
    )
    for i in range(6):
        mem.record_turn(
            session_id="day26_sess",
            question=f"Check department count batch {i}",
            answer="Department distribution stable.",
            route="FAST_QUERY",
            resolved_columns=["department_name"],
            topic="dept",
            user_id="u1",
        )

    ctx = mem.resolve_followup_context(
        session_id="day26_sess",
        question="Compare earlier pay findings with total rev",
        user_id="u1",
    )
    assert (
        "salary" in ctx["mentioned_columns"]
        or "total_revenue" in ctx["mentioned_columns"]
    )
    assert any(t["turn_index"] == 1 for t in ctx["relevant_turns"])

    # Verify AIService includes query-scoped active_dataset context without dropping schema
    captured_messages: list[list[dict]] = []

    async def _fake_complete(self, messages):
        captured_messages.append(messages)
        return "Grounded response."

    monkeypatch.setattr(AIService, "_complete_messages", _fake_complete)
    ai = AIService()
    import asyncio

    out = asyncio.run(
        ai.answer_question(
            question="Compare customer lifetime value and salary",
            context={
                "relevant_turns": ctx["relevant_turns"],
                "active_dataset": {
                    "dataset_id": "ds_hr",
                    "version": 0,
                    "rows": 100,
                    "cols": 6,
                    "schema": meta["columns"],
                    "last_topic": "compensation",
                    "last_columns": ["salary"],
                },
            },
            history=[],
        )
    )
    assert out == "Grounded response."
    sent_blob = json.dumps(captured_messages[0])
    assert "ds_hr" in sent_blob
    assert "customerLifetimeValue" in sent_blob
    assert "salary" in sent_blob


def test_day26_comparison_benchmark_passes():
    report = run_benchmark()
    assert SCRATCH_OUTPUT_PATH.exists()
    assert report["all_checks_passed"] is True
    assert report["column_mapping"]["tuned_accuracy_pct"] == 100.0
    assert (
        report["column_mapping"]["tuned_accuracy_pct"]
        > report["column_mapping"]["baseline_accuracy_pct"]
    )
    assert report["invalid_column_guard"]["zero_invalid_column_executions"] is True
    assert report["wide_schema_compactness"]["tuned_trailing_retained"] is True
    assert report["prior_turn_hybrid_recall"]["tuned_hybrid_recalled_turn0"] is True
    assert report["prior_turn_hybrid_recall"]["zero_cross_dataset_leakage"] is True
