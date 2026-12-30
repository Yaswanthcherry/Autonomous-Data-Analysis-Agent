"""
Dataset-Aware Session Memory (`AnalysisMemory`).

Tracks active `dataset_id`, versioned file paths, sanitized schema/metadata,
and prior analytical context strictly per `session_id` — without dumping raw
dataset rows into prompt history.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.retrieval.dataset_retriever import (
    retrieve_relevant_chunks,
    retrieve_relevant_schema,
    validate_or_resolve_columns,
)

_RAW_DATA_KEYS = frozenset(
    {
        "raw_rows",
        "rows_data",
        "records",
        "df_records",
        "sample_rows",
        "raw_data",
        "head_rows",
    }
)

_FOLLOWUP_CUES = (
    "now ",
    "compare",
    "visualize",
    "visualise",
    "plot",
    "chart",
    "graph",
    "the results",
    "those results",
    "that result",
    "break down",
    "breakdown",
    "group by",
    "grouped by",
    "by gender",
    "by sex",
    "by class",
    "by age",
    "by category",
    "what about",
    "and for",
    "same for",
    "show it",
    "show that",
    "them",
)

# Common natural-language synonyms -> likely column names
_COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "gender": ("sex", "gender"),
    "sex": ("sex", "gender"),
    "survival": ("survived", "survival", "outcome", "target"),
    "survived": ("survived", "survival", "outcome", "target"),
    "class": ("pclass", "class", "passenger_class", "tier", "category"),
    "fare": ("fare", "price", "cost", "ticket_fare"),
    "age": ("age",),
    "income": ("income", "salary", "revenue", "wage"),
    "salary": ("salary", "income", "wage"),
}


def to_python_native(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars into pure Python primitives for msgpack/JSON."""
    if obj is None:
        return None
    # Note: np.float64 subclasses float, so check .item() BEFORE isinstance(..., float)!
    if hasattr(obj, "item") and callable(obj.item):
        try:
            obj = obj.item()
        except Exception:
            pass
    if type(obj) in (str, bool, int, float):
        return obj
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_python_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_python_native(v) for v in obj]
    return str(obj)


def sanitize_schema_metadata(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    """
    Strip any raw row dumps and keep only schema/aggregate metadata
    (shape, column names, dtypes, kinds, null counts, summary stats).
    """
    if not metadata:
        return {}

    cleaned: dict[str, Any] = {}
    for key, val in metadata.items():
        if key in _RAW_DATA_KEYS:
            continue
        if key == "columns" and isinstance(val, list):
            safe_cols = []
            for col in val:
                if not isinstance(col, dict):
                    continue
                stats = col.get("stats") or {}
                safe_stats = {
                    sk: to_python_native(sv)
                    for sk, sv in stats.items()
                    if sk not in _RAW_DATA_KEYS
                }
                safe_cols.append(
                    {
                        "name": col.get("name"),
                        "dtype": col.get("dtype"),
                        "kind": col.get("kind"),
                        "null_count": int(col.get("null_count", 0)),
                        "null_pct": float(col.get("null_pct", 0.0)),
                        "unique_count": int(col.get("unique_count", 0)),
                        "stats": safe_stats,
                    }
                )
            cleaned["columns"] = safe_cols
        else:
            cleaned[key] = to_python_native(val)
    return cleaned


class DatasetVersionRef(BaseModel):
    """Immutable metadata reference to a dataset version (v0 = original)."""

    version: int
    dataset_id: str
    file_path: str
    rows: Optional[int] = None
    cols: Optional[int] = None
    description: str = "original"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class AnalyticalTurn(BaseModel):
    """Compact summary of a single analytical Q&A turn (no raw dataset rows)."""

    turn_index: int
    question: str
    route: str
    answer_summary: str
    resolved_columns: list[str] = Field(default_factory=list)
    topic: Optional[str] = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    result_data: Optional[dict[str, Any]] = None
    chart_spec: Optional[dict[str, Any]] = None
    active_version: int = 0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class SessionAnalysisState(BaseModel):
    """All analytical context scoped strictly to one `session_id`."""

    session_id: str
    user_id: Optional[str] = None
    active_dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    original_file_path: Optional[str] = None
    active_file_path: Optional[str] = None
    active_version: int = 0
    versions: list[DatasetVersionRef] = Field(default_factory=list)
    schema_metadata: dict[str, Any] = Field(default_factory=dict)
    analytical_history: list[AnalyticalTurn] = Field(default_factory=list)
    last_topic: Optional[str] = None
    last_columns: list[str] = Field(default_factory=list)
    last_result_data: Optional[dict[str, Any]] = None
    last_chart_spec: Optional[dict[str, Any]] = None
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class AnalysisMemory:
    """
    Thread-safe store managing `SessionAnalysisState` strictly keyed by `session_id`.

    Ensures:
    1. Active dataset & schema metadata persist across multi-turn follow-ups.
    2. Raw dataset rows are never injected into prompt history.
    3. Different sessions (and users) remain strictly isolated.
    """

    def __init__(self, max_turns_per_session: int = 25) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionAnalysisState] = {}
        self._max_turns = max_turns_per_session

    def get(
        self, session_id: str, user_id: Optional[str] = None
    ) -> Optional[SessionAnalysisState]:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            self._assert_owner(state, user_id)
            return state.model_copy(deep=True)

    def get_or_create(
        self,
        session_id: str,
        user_id: Optional[str] = None,
    ) -> SessionAnalysisState:
        if not session_id or not str(session_id).strip():
            raise ValueError("session_id must be a non-empty string")
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionAnalysisState(session_id=session_id, user_id=user_id)
                self._sessions[session_id] = state
            else:
                self._assert_owner(state, user_id)
                if state.user_id is None and user_id is not None:
                    state.user_id = user_id
            return state.model_copy(deep=True)

    def set_active_dataset(
        self,
        session_id: str,
        dataset_id: str,
        file_path: str,
        schema_metadata: dict[str, Any],
        dataset_name: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> SessionAnalysisState:
        """Bind or update the active dataset & sanitized schema metadata for a session."""
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionAnalysisState(session_id=session_id, user_id=user_id)
                self._sessions[session_id] = state
            else:
                self._assert_owner(state, user_id)
                if state.user_id is None and user_id is not None:
                    state.user_id = user_id

            safe_meta = sanitize_schema_metadata(schema_metadata)
            dataset_changed = state.active_dataset_id != dataset_id

            state.active_dataset_id = dataset_id
            state.dataset_name = dataset_name or state.dataset_name
            state.schema_metadata = safe_meta
            state.updated_at = datetime.now(timezone.utc).isoformat()

            if dataset_changed or not state.original_file_path:
                state.original_file_path = file_path
                state.active_file_path = file_path
                state.active_version = 0
                state.versions = [
                    DatasetVersionRef(
                        version=0,
                        dataset_id=dataset_id,
                        file_path=file_path,
                        rows=safe_meta.get("rows"),
                        cols=safe_meta.get("cols"),
                        description="original",
                    )
                ]
                if dataset_changed:
                    # Reset dataset-specific analytical state when switching datasets
                    state.last_topic = None
                    state.last_columns = []
                    state.last_result_data = None
                    state.last_chart_spec = None

            return state.model_copy(deep=True)

    def update_schema_metadata(
        self,
        session_id: str,
        schema_metadata: dict[str, Any],
        user_id: Optional[str] = None,
    ) -> SessionAnalysisState:
        """Update cached schema metadata for the active dataset without touching raw rows."""
        with self._lock:
            state = self._require_session(session_id, user_id)
            state.schema_metadata = sanitize_schema_metadata(schema_metadata)
            state.updated_at = datetime.now(timezone.utc).isoformat()
            return state.model_copy(deep=True)

    def register_version(
        self,
        session_id: str,
        new_file_path: str,
        rows: int,
        cols: int,
        description: str,
        schema_metadata: Optional[dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> DatasetVersionRef:
        """
        Record a new versioned copy of the dataset after an approved transformation.
        Original v0 file_path remains immutable.
        """
        with self._lock:
            state = self._require_session(session_id, user_id)
            next_version = state.active_version + 1
            ref = DatasetVersionRef(
                version=next_version,
                dataset_id=state.active_dataset_id or "",
                file_path=new_file_path,
                rows=rows,
                cols=cols,
                description=description,
            )
            state.versions.append(ref)
            state.active_version = next_version
            state.active_file_path = new_file_path
            if schema_metadata is not None:
                state.schema_metadata = sanitize_schema_metadata(schema_metadata)
            state.updated_at = datetime.now(timezone.utc).isoformat()
            return ref.model_copy(deep=True)

    def record_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        route: str,
        resolved_columns: Optional[list[str]] = None,
        metrics: Optional[dict[str, Any]] = None,
        result_data: Optional[dict[str, Any]] = None,
        chart_spec: Optional[dict[str, Any]] = None,
        topic: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> AnalyticalTurn:
        """Append a compact analytical turn to the session's history."""
        with self._lock:
            state = self._require_session(session_id, user_id)
            compact_answer = answer.strip()
            if len(compact_answer) > 800:
                compact_answer = compact_answer[:797] + "..."

            safe_result_data = self._compact_result_data(result_data)
            cols = list(dict.fromkeys(resolved_columns or []))

            turn = AnalyticalTurn(
                turn_index=len(state.analytical_history) + 1,
                question=question.strip(),
                route=route,
                answer_summary=compact_answer,
                resolved_columns=cols,
                topic=topic or state.last_topic,
                metrics=metrics or {},
                result_data=safe_result_data,
                chart_spec=chart_spec,
                active_version=state.active_version,
            )
            state.analytical_history.append(turn)
            if len(state.analytical_history) > self._max_turns:
                state.analytical_history = state.analytical_history[-self._max_turns :]

            if topic:
                state.last_topic = topic
            if cols:
                state.last_columns = cols
            if safe_result_data is not None:
                state.last_result_data = safe_result_data
            if chart_spec is not None:
                state.last_chart_spec = chart_spec
            state.updated_at = datetime.now(timezone.utc).isoformat()
            return turn.model_copy(deep=True)

    def resolve_followup_context(
        self,
        session_id: str,
        question: str,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Resolve schema columns, active dataset metadata, and prior analytical
        context for a follow-up question in this session.
        """
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return {
                    "session_id": session_id,
                    "active_dataset_id": None,
                    "active_version": 0,
                    "is_followup": False,
                    "schema_summary": [],
                    "mentioned_columns": [],
                    "inherited_columns": [],
                    "inherited_topic": None,
                    "last_result_data": None,
                    "recent_turns": [],
                }
            self._assert_owner(state, user_id)

            q_lower = question.lower().strip()
            schema_cols = state.schema_metadata.get("columns", [])
            mentioned = self.match_columns_in_text(question, schema_cols)

            is_followup = any(cue in q_lower for cue in _FOLLOWUP_CUES) or (
                bool(state.analytical_history) and not mentioned
            )

            # Combine explicitly mentioned columns with inherited columns when following up
            inherited_cols = list(state.last_columns)
            effective_cols = list(
                dict.fromkeys(mentioned + (inherited_cols if is_followup else []))
            )

            compact_schema = [
                {
                    "name": c.get("name"),
                    "dtype": c.get("dtype"),
                    "kind": c.get("kind"),
                    "null_count": c.get("null_count", 0),
                    "unique_count": c.get("unique_count", 0),
                }
                for c in schema_cols
            ]

            relevant_schema = retrieve_relevant_schema(
                question, compact_schema, top_k=12
            )

            recent_turns = [
                {
                    "turn_index": t.turn_index,
                    "question": t.question,
                    "answer_summary": t.answer_summary,
                    "resolved_columns": t.resolved_columns,
                    "topic": t.topic,
                    "dataset_id": state.active_dataset_id,
                    "dataset_version": state.active_version,
                }
                for t in state.analytical_history[-5:]
            ]

            all_turns = [
                {
                    "turn_index": t.turn_index,
                    "question": t.question,
                    "answer_summary": t.answer_summary,
                    "resolved_columns": t.resolved_columns,
                    "topic": t.topic,
                    "dataset_id": state.active_dataset_id,
                    "dataset_version": t.active_version,
                }
                for t in state.analytical_history
            ]
            relevant_turns = retrieve_relevant_chunks(
                question,
                all_turns,
                top_k=5,
                dataset_id=state.active_dataset_id,
                dataset_version=state.active_version,
            )

            return {
                "session_id": state.session_id,
                "active_dataset_id": state.active_dataset_id,
                "dataset_name": state.dataset_name,
                "active_file_path": state.active_file_path,
                "original_file_path": state.original_file_path,
                "active_version": state.active_version,
                "row_count": state.schema_metadata.get("rows"),
                "col_count": state.schema_metadata.get("cols"),
                "is_followup": is_followup,
                "schema_summary": compact_schema,
                "relevant_schema_summary": relevant_schema,
                "mentioned_columns": mentioned,
                "inherited_columns": inherited_cols,
                "effective_columns": effective_cols,
                "inherited_topic": state.last_topic,
                "last_result_data": state.last_result_data,
                "recent_turns": recent_turns,
                "relevant_turns": relevant_turns,
            }

    @staticmethod
    def match_columns_in_text(
        text: str, schema_columns: list[dict[str, Any]]
    ) -> list[str]:
        """Match column names, synonyms, abbreviations, and fuzzy names via hybrid retrieval."""
        if not text or not schema_columns:
            return []
        resolution = validate_or_resolve_columns(text, schema_columns, top_k=6)
        if resolution.matched_columns:
            return resolution.matched_columns

        # Preserved fallback check for exact whole-word synonym map entries
        q_lower = text.lower()
        tokens = set(re.findall(r"[a-z0-9_]+", q_lower))
        col_lookup = {
            str(c.get("name", "")).lower(): str(c.get("name", ""))
            for c in schema_columns
            if c.get("name")
        }
        matched: list[str] = []
        for col_lower, col_orig in col_lookup.items():
            if col_lower in tokens or re.search(
                rf"\b{re.escape(col_lower)}\b", q_lower
            ):
                if col_orig not in matched:
                    matched.append(col_orig)
        for keyword, candidate_names in _COLUMN_SYNONYMS.items():
            if keyword in tokens or re.search(rf"\b{re.escape(keyword)}\b", q_lower):
                for cand in candidate_names:
                    if cand in col_lookup and col_lookup[cand] not in matched:
                        matched.append(col_lookup[cand])
                        break
        return matched

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def reset_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def _require_session(
        self, session_id: str, user_id: Optional[str]
    ) -> SessionAnalysisState:
        state = self._sessions.get(session_id)
        if state is None:
            state = SessionAnalysisState(session_id=session_id, user_id=user_id)
            self._sessions[session_id] = state
        else:
            self._assert_owner(state, user_id)
        return state

    @staticmethod
    def _assert_owner(state: SessionAnalysisState, user_id: Optional[str]) -> None:
        if (
            state.user_id is not None
            and user_id is not None
            and str(state.user_id) != str(user_id)
        ):
            raise PermissionError(
                f"Session '{state.session_id}' belongs to a different user"
            )

    @staticmethod
    def _compact_result_data(
        result_data: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        if result_data is None:
            return None
        safe: dict[str, Any] = {}
        for k, v in result_data.items():
            if k in _RAW_DATA_KEYS:
                continue
            if isinstance(v, list) and len(v) > 50:
                safe[k] = to_python_native(v[:50])
            else:
                safe[k] = to_python_native(v)
        return safe


# Shared singleton instance
analysis_memory = AnalysisMemory()
