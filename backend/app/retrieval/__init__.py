"""Dataset-aware hybrid retrieval & column validation package (Day 26 — Track B)."""

from app.retrieval.dataset_retriever import (
    ColumnResolutionResult,
    HybridDatasetRetriever,
    RetrievedSchemaItem,
    build_query_scoped_context,
    resolve_best_column,
    retrieve_relevant_chunks,
    retrieve_relevant_schema,
    validate_or_resolve_columns,
)

__all__ = [
    "ColumnResolutionResult",
    "HybridDatasetRetriever",
    "RetrievedSchemaItem",
    "build_query_scoped_context",
    "resolve_best_column",
    "retrieve_relevant_chunks",
    "retrieve_relevant_schema",
    "validate_or_resolve_columns",
]
