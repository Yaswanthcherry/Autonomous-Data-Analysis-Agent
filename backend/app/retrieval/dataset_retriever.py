"""
Dataset-Aware Hybrid Retrieval & Pre-Execution Column Validation (Day 26 — Track B).

Combines:
  1. Normalized Lexical BM25 (camelCase/snake_case splitting, plural stemming,
     analytics synonym/abbreviation expansion, dtype/kind tags, categorical top values)
  2. Dense/Subword TF-IDF Cosine Similarity (word + char_wb n-grams via scikit-learn)
  3. Typo-tolerant Fuzzy Matching (`difflib.SequenceMatcher`)
  4. Reciprocal Rank Fusion (RRF) + Strict Pre-Execution Column Validation

All retrieval operates strictly on sanitized schema metadata, column dictionaries,
documentation chunks, and compact turn history—NEVER raw dataset row dumps.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import math
import re
from typing import Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

_RAW_FORBIDDEN_KEYS = frozenset(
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

# Bidirectional domain synonym / abbreviation groups
# (Aggregation words like 'total', 'sum', 'mean', 'avg' stay separate from target nouns)
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("qty", "quantity", "units", "volume"),
    ("amt", "amount"),
    ("rev", "revenue", "sales", "turnover"),
    ("sal", "salary", "income", "wage", "pay", "compensation", "remuneration"),
    ("dept", "department", "division", "team"),
    ("cust", "customer", "client", "buyer", "user"),
    ("sex", "gender"),
    ("surv", "survived", "survival"),
    ("pclass", "class", "tier", "grade", "passenger"),
    ("fare", "price", "cost", "ticket", "charge"),
    ("pct", "percent", "percentage", "ratio"),
    ("tenure", "duration", "months", "longevity"),
    ("txn", "transaction", "order", "purchase"),
    ("attrition", "churn", "turnover"),
    ("lat", "latitude"),
    ("lon", "lng", "longitude"),
    ("dob", "birth", "birthdate"),
    ("loc", "region", "country", "location", "city", "state"),
)

_SYNONYM_LOOKUP: dict[str, set[str]] = {}
for _group in _SYNONYM_GROUPS:
    _gset = set(_group)
    for _tok in _group:
        _SYNONYM_LOOKUP.setdefault(_tok, set()).update(_gset - {_tok})

# Query phrases/nouns that are valid analytical words and NEVER trigger
# "hallucinated/missing column" alarms when no column matches them directly.
_GENERIC_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "all",
        "any",
        "column",
        "columns",
        "col",
        "cols",
        "feature",
        "features",
        "field",
        "fields",
        "dataset",
        "data",
        "table",
        "rows",
        "row",
        "records",
        "record",
        "values",
        "value",
        "null",
        "nulls",
        "missing",
        "nan",
        "duplicate",
        "duplicates",
        "dtype",
        "dtypes",
        "type",
        "types",
        "numeric",
        "numerical",
        "categorical",
        "datetime",
        "summary",
        "overview",
        "stats",
        "statistics",
        "stat",
        "distribution",
        "distributions",
        "correlation",
        "correlations",
        "outlier",
        "outliers",
        "anomaly",
        "anomalies",
        "mean",
        "average",
        "avg",
        "median",
        "mode",
        "sum",
        "total",
        "min",
        "minimum",
        "max",
        "maximum",
        "std",
        "standard",
        "deviation",
        "variance",
        "count",
        "counts",
        "unique",
        "distinct",
        "cardinality",
        "memory",
        "size",
        "shape",
        "head",
        "tail",
        "top",
        "first",
        "last",
        "sample",
        "results",
        "result",
        "analysis",
        "report",
        "insights",
        "pattern",
        "patterns",
        "imbalance",
        "churn",
        "survival",
        "rate",
        "percentage",
        "percent",
        "it",
        "them",
        "this",
        "that",
        "these",
        "those",
        "everything",
        "each",
        "every",
        "both",
        "group",
        "groups",
        "grouped",
        "comparison",
        "compare",
        "overall",
        "metric",
        "metrics",
        "model",
        "models",
        "dataset_id",
        "version",
        "score",
        "target",
        "number",
        "there",
        "available",
        "present",
        "entire",
        "whole",
        "my",
        "the",
        "this",
        "age",  # Wait: handled dynamically if 'age' isn't in schema? Keep generic only:
    }
)
# Remove domain column names like age/score/churn/survival from generic stopwords
_SAFE_GENERIC_TERMS = _GENERIC_QUERY_STOPWORDS - {
    "age",
    "score",
    "churn",
    "survival",
    "size",
    "rate",
}

_EXPLICIT_COL_CLAUSE_RE = re.compile(
    r"(?:`([^`]+)`|"
    r"\b(?:mean|average|avg|sum|total|min|minimum|max|maximum|median|std|"
    r"standard\s+deviation|variance|unique(?:\s+values)?|value\s+counts?|"
    r"distribution|counts?)\s+(?:of|for|in)\s+(?:column\s+)?([a-zA-Z0-9_.-]+)|"
    r"\b(?:grouped?\s+by|by|column|feature)\s+([a-zA-Z0-9_.-]+))",
    re.IGNORECASE,
)


class RetrievedSchemaItem(BaseModel):
    """Ranked schema column or metadata item returned by hybrid retrieval."""

    model_config = ConfigDict(extra="forbid")

    name: str
    score: float = Field(ge=0.0, le=1.0)
    match_reason: str
    dtype: str = ""
    kind: str = ""
    null_count: int = 0
    unique_count: int = 0
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class ColumnResolutionResult(BaseModel):
    """Validated mapping from natural-language terms to actual schema columns."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    matched_columns: list[str] = Field(default_factory=list)
    ranked_matches: list[RetrievedSchemaItem] = Field(default_factory=list)
    explicit_unknown_terms: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    retrieval_mode: str = "hybrid_bm25_tfidf_rrf"


def _simple_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_identifier_tokens(
    text: str, *, expand_synonyms: bool = True
) -> list[str]:
    """
    Split snake_case, kebab-case, and camelCase identifiers into normalized lowercase
    tokens, optionally adding stemmed and synonym/abbreviation expansions.
    """
    if not text:
        return []
    # Split camelCase / PascalCase boundaries
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    raw_tokens = re.findall(r"[a-z0-9]+", spaced.lower())

    out: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        stemmed = _simple_stem(tok)
        for cand in (tok, stemmed):
            if cand and cand not in seen:
                seen.add(cand)
                out.append(cand)
        if expand_synonyms:
            for alt_base in (tok, stemmed):
                for syn in sorted(_SYNONYM_LOOKUP.get(alt_base, ())):
                    if syn not in seen:
                        seen.add(syn)
                        out.append(syn)
    return out


def _bm25_scores(
    query_tokens: list[str],
    docs_tokens: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avgdl = max(1.0, sum(len(d) for d in docs_tokens) / n_docs)
    df_counts: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for doc in docs_tokens:
        c = Counter(doc)
        tfs.append(c)
        for tok in c.keys():
            df_counts[tok] += 1

    scores: list[float] = []
    for doc, tf_map in zip(docs_tokens, tfs):
        dl = len(doc)
        s = 0.0
        for q_tok in query_tokens:
            df = df_counts.get(q_tok, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf_map.get(q_tok, 0)
            if freq == 0:
                continue
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            s += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(s)
    return scores


def _extract_word_and_char_ngrams(text: str) -> Counter[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    feats: Counter[str] = Counter()
    for i, w in enumerate(words):
        feats[f"w:{w}"] += 1
        if i + 1 < len(words):
            feats[f"b:{w}_{words[i + 1]}"] += 1
        padded = f" {w} "
        plen = len(padded)
        for n in (3, 4):
            if plen >= n:
                for start in range(plen - n + 1):
                    feats[f"c:{padded[start : start + n]}"] += 1
    return feats


def _tfidf_cosine_scores(query_text: str, doc_texts: list[str]) -> list[float]:
    n_docs = len(doc_texts)
    if n_docs == 0 or not query_text.strip():
        return [0.0] * n_docs

    q_tf = _extract_word_and_char_ngrams(query_text)
    if not q_tf:
        return [0.0] * n_docs

    doc_tfs = [_extract_word_and_char_ngrams(d) for d in doc_texts]
    df: Counter[str] = Counter()
    for tf_map in doc_tfs:
        for feat in tf_map:
            df[feat] += 1

    total_docs = n_docs + 1
    idf: dict[str, float] = {
        feat: math.log((1.0 + total_docs) / (1.0 + cnt + 1.0)) + 1.0
        for feat, cnt in df.items()
    }
    for feat in q_tf:
        if feat not in idf:
            idf[feat] = math.log((1.0 + total_docs) / 2.0) + 1.0

    q_vec = {feat: (1.0 + math.log(cnt)) * idf[feat] for feat, cnt in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    if q_norm == 0.0:
        return [0.0] * n_docs

    scores: list[float] = []
    for tf_map in doc_tfs:
        if not tf_map:
            scores.append(0.0)
            continue
        dot = 0.0
        d_norm_sq = 0.0
        for feat, cnt in tf_map.items():
            w = (1.0 + math.log(cnt)) * idf.get(feat, 1.0)
            d_norm_sq += w * w
            if feat in q_vec:
                dot += w * q_vec[feat]
        d_norm = math.sqrt(d_norm_sq)
        if d_norm == 0.0:
            scores.append(0.0)
        else:
            scores.append(round(max(0.0, min(1.0, dot / (q_norm * d_norm))), 6))
    return scores


def _fuzzy_similarity(query: str, col_name: str, q_tokens: list[str]) -> float:
    col_norm = " ".join(normalize_identifier_tokens(col_name, expand_synonyms=False))
    if not col_norm:
        return 0.0
    col_lower = col_name.lower()
    best = SequenceMatcher(None, query.lower(), col_lower).ratio() * 0.6
    for tok in q_tokens:
        if len(tok) < 3:
            continue
        r1 = SequenceMatcher(None, tok, col_lower).ratio()
        r2 = max(
            (SequenceMatcher(None, tok, ct).ratio() for ct in col_norm.split()),
            default=0.0,
        )
        best = max(best, r1, r2)
    return float(best)


def _rank_list(scores: list[float]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranks = [len(scores)] * len(scores)
    for r, idx in enumerate(order, start=1):
        ranks[idx] = r if scores[idx] > 0 else len(scores) + 1
    return ranks


def _extract_explicit_clause_terms(query: str) -> list[str]:
    """Extract target terms explicitly named after metric/group clauses or backticks."""
    terms: list[str] = []
    for match in _EXPLICIT_COL_CLAUSE_RE.finditer(query or ""):
        raw = match.group(1) or match.group(2) or match.group(3) or ""
        cleaned = raw.strip().strip("`'\"?!.,;:")
        if not cleaned:
            continue
        low = cleaned.lower()
        if low in _SAFE_GENERIC_TERMS:
            continue
        if low not in [t.lower() for t in terms]:
            terms.append(cleaned)
    return terms


class HybridDatasetRetriever:
    """
    Zero-external-API hybrid retriever (BM25 + TF-IDF cosine + fuzzy + RRF)
    for sanitized dataset schemas, column dictionaries, docs, and prior turns.
    """

    @staticmethod
    def _col_doc_text(
        col: dict[str, Any],
        descriptions: Optional[dict[str, str]] = None,
    ) -> str:
        name = str(col.get("name") or "")
        parts = [name]
        parts.extend(normalize_identifier_tokens(name, expand_synonyms=True))
        kind = str(col.get("kind") or "")
        dtype = str(col.get("dtype") or "")
        if kind:
            parts.append(kind)
        if dtype:
            parts.append(dtype)
        stats = col.get("stats") or {}
        if isinstance(stats, dict):
            top_vals = stats.get("top_values")
            if isinstance(top_vals, dict):
                parts.extend(str(k) for k in list(top_vals.keys())[:5])
        desc = (descriptions or {}).get(name) or col.get("description") or ""
        if desc:
            parts.append(str(desc))
        return " ".join(parts)

    def resolve_columns(
        self,
        query: str,
        columns: Sequence[dict[str, Any]],
        *,
        descriptions: Optional[dict[str, str]] = None,
        top_k: int = 5,
        min_score: float = 0.24,
    ) -> ColumnResolutionResult:
        if not query or not columns:
            return ColumnResolutionResult(is_valid=True)

        col_list = [c for c in columns if isinstance(c, dict) and c.get("name")]
        if not col_list:
            return ColumnResolutionResult(is_valid=True)

        q_str = query.strip()
        q_lower = q_str.lower()
        q_norm_phrase = " ".join(
            normalize_identifier_tokens(q_str, expand_synonyms=False)
        )
        q_tokens_plain = re.findall(r"[a-z0-9_]+", q_lower)
        q_tokens_expanded = normalize_identifier_tokens(q_str, expand_synonyms=True)
        q_expanded_str = " ".join(q_tokens_expanded)

        doc_texts = [self._col_doc_text(c, descriptions) for c in col_list]
        docs_tokens = [
            normalize_identifier_tokens(txt, expand_synonyms=False) for txt in doc_texts
        ]

        bm25 = _bm25_scores(q_tokens_expanded, docs_tokens)
        dense = _tfidf_cosine_scores(f"{q_str} {q_expanded_str}", doc_texts)
        fuzzy = [
            _fuzzy_similarity(q_str, str(c["name"]), q_tokens_plain) for c in col_list
        ]

        bm25_ranks = _rank_list(bm25)
        dense_ranks = _rank_list(dense)
        fuzzy_ranks = _rank_list(fuzzy)

        rrf_k = 10.0
        scored: list[tuple[float, str, int]] = []
        max_bm25 = max(bm25) if bm25 and max(bm25) > 0 else 1.0

        for idx, col in enumerate(col_list):
            col_name = str(col["name"])
            col_low = col_name.lower()
            col_plain_tokens = normalize_identifier_tokens(
                col_name, expand_synonyms=False
            )
            col_plain_phrase = " ".join(col_plain_tokens)

            # Exact whole-identifier or spaced phrase match gets deterministic boost
            exact_hit = bool(
                re.search(rf"(?<![a-z0-9_]){re.escape(col_low)}(?![a-z0-9_])", q_lower)
                or (
                    len(col_plain_tokens) >= 2
                    and re.search(rf"\b{re.escape(col_plain_phrase)}\b", q_norm_phrase)
                )
            )
            # Check explicit synonym token hit against column tokens
            syn_hit = bool(
                set(q_tokens_expanded) & set(col_plain_tokens)
                and any(
                    _SYNONYM_LOOKUP.get(qt, set()) & set(col_plain_tokens)
                    for qt in q_tokens_plain
                )
            )
            fuzzy_hit = fuzzy[idx] >= 0.80 and max(dense[idx], bm25[idx]) > 0

            # RRF component normalized smoothly into [0, 1]
            rrf_raw = (
                1.0 / (rrf_k + bm25_ranks[idx])
                + 1.0 / (rrf_k + dense_ranks[idx])
                + 0.7 * (1.0 / (rrf_k + fuzzy_ranks[idx]))
            )
            max_possible_rrf = 2.7 / (rrf_k + 1.0)
            hybrid_norm = min(1.0, rrf_raw / max_possible_rrf)

            lexical_norm = min(1.0, bm25[idx] / max_bm25) if bm25[idx] > 0 else 0.0
            dense_norm = dense[idx]

            combined = 0.45 * hybrid_norm + 0.30 * dense_norm + 0.25 * lexical_norm
            reason = "hybrid_rrf"
            if exact_hit:
                combined = max(combined, 0.96)
                reason = "exact_identifier"
            elif syn_hit:
                combined = max(combined, 0.84)
                reason = "synonym_expansion"
            elif fuzzy_hit:
                combined = max(combined, 0.76)
                reason = "fuzzy_typo_match"

            scored.append((round(min(1.0, combined), 4), reason, idx))

        scored.sort(key=lambda item: (-item[0], item[2]))

        ranked_items: list[RetrievedSchemaItem] = []
        matched_names: list[str] = []
        for score, reason, idx in scored:
            col = col_list[idx]
            item = RetrievedSchemaItem(
                name=str(col["name"]),
                score=score,
                match_reason=reason,
                dtype=str(col.get("dtype") or ""),
                kind=str(col.get("kind") or ""),
                null_count=int(col.get("null_count") or 0),
                unique_count=int(col.get("unique_count") or 0),
                bm25_rank=bm25_ranks[idx] if bm25[idx] > 0 else None,
                dense_rank=dense_ranks[idx] if dense[idx] > 0 else None,
            )
            if len(ranked_items) < max(1, top_k):
                ranked_items.append(item)
            if score >= min_score and (reason != "hybrid_rrf" or score >= 0.45):
                matched_names.append(str(col["name"]))

        # Validate explicit named targets against real schema columns
        explicit_terms = _extract_explicit_clause_terms(q_str)
        unknown_terms: list[str] = []
        for term in explicit_terms:
            term_tokens = normalize_identifier_tokens(term, expand_synonyms=True)
            specific_tokens = [t for t in term_tokens if t not in _SAFE_GENERIC_TERMS]
            # Filter out generic words that came from multi-word captures
            if not specific_tokens:
                continue
            matched_term = False
            for col in col_list:
                c_name = str(col["name"]).lower()
                c_tokens = set(
                    normalize_identifier_tokens(c_name, expand_synonyms=True)
                )
                if term.lower() == c_name:
                    matched_term = True
                    break
                if set(specific_tokens) & c_tokens:
                    matched_term = True
                    break
                if SequenceMatcher(None, term.lower(), c_name).ratio() >= 0.78:
                    matched_term = True
                    break
            if not matched_term:
                unknown_terms.append(term)

        suggestions = [it.name for it in ranked_items[:3]]
        return ColumnResolutionResult(
            is_valid=len(unknown_terms) == 0,
            matched_columns=matched_names,
            ranked_matches=ranked_items,
            explicit_unknown_terms=unknown_terms,
            suggestions=suggestions,
        )

    def retrieve_schema(
        self,
        query: str,
        columns: Sequence[dict[str, Any]],
        *,
        descriptions: Optional[dict[str, str]] = None,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Select top-K sanitized column entries most relevant to `query`."""
        col_list = [c for c in columns if isinstance(c, dict) and c.get("name")]
        if len(col_list) <= top_k or not query.strip():
            return list(col_list[:top_k])

        resolution = self.resolve_columns(
            query,
            col_list,
            descriptions=descriptions,
            top_k=top_k,
            min_score=0.0,
        )
        by_name = {str(c["name"]): c for c in col_list}
        selected: list[dict[str, Any]] = []
        for item in resolution.ranked_matches[:top_k]:
            col = by_name.get(item.name)
            if col is not None:
                entry = dict(col)
                entry["_retrieval_score"] = item.score
                selected.append(entry)
        return selected

    def retrieve_chunks(
        self,
        query: str,
        chunks: Sequence[dict[str, Any]],
        *,
        top_k: int = 5,
        dataset_id: Optional[str] = None,
        dataset_version: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid BM25 + TF-IDF cosine + RRF retrieval over documentation/dictionary
        chunks or prior analytical turns, strictly scoped by `dataset_id`/`dataset_version`.
        """
        scoped: list[dict[str, Any]] = []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            if any(k in chunk for k in _RAW_FORBIDDEN_KEYS):
                continue
            if dataset_id is not None and chunk.get("dataset_id") not in (
                None,
                "",
                dataset_id,
            ):
                continue
            if dataset_version is not None and chunk.get("dataset_version") is not None:
                if int(chunk["dataset_version"]) != int(dataset_version):
                    continue
            scoped.append(chunk)

        if not scoped or not query.strip():
            return scoped[:top_k]

        doc_texts: list[str] = []
        for ch in scoped:
            text_parts = [
                str(ch.get("title") or ""),
                str(ch.get("text") or ""),
                str(ch.get("question") or ""),
                str(ch.get("answer_summary") or ""),
                str(ch.get("topic") or ""),
                " ".join(str(c) for c in (ch.get("resolved_columns") or [])),
            ]
            doc_texts.append(" ".join(p for p in text_parts if p).strip())

        q_expanded = normalize_identifier_tokens(query, expand_synonyms=True)
        docs_tokens = [
            normalize_identifier_tokens(t, expand_synonyms=True) for t in doc_texts
        ]
        bm25 = _bm25_scores(q_expanded, docs_tokens)
        dense = _tfidf_cosine_scores(f"{query} {' '.join(q_expanded)}", doc_texts)

        b_ranks = _rank_list(bm25)
        d_ranks = _rank_list(dense)
        rrf_k = 10.0

        ranked: list[tuple[float, int]] = []
        for idx in range(len(scoped)):
            rrf = (1.0 / (rrf_k + b_ranks[idx])) + (1.0 / (rrf_k + d_ranks[idx]))
            if bm25[idx] == 0 and dense[idx] == 0:
                rrf = 0.0
            ranked.append((round(rrf, 6), idx))

        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        results: list[dict[str, Any]] = []
        for score, idx in ranked[:top_k]:
            item = dict(scoped[idx])
            item["_retrieval_score"] = score
            results.append(item)
        return results


_shared_retriever = HybridDatasetRetriever()


def retrieve_relevant_schema(
    query: str,
    columns: Sequence[dict[str, Any]],
    *,
    descriptions: Optional[dict[str, str]] = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    return _shared_retriever.retrieve_schema(
        query, columns, descriptions=descriptions, top_k=top_k
    )


def retrieve_relevant_chunks(
    query: str,
    chunks: Sequence[dict[str, Any]],
    *,
    top_k: int = 5,
    dataset_id: Optional[str] = None,
    dataset_version: Optional[int] = None,
) -> list[dict[str, Any]]:
    return _shared_retriever.retrieve_chunks(
        query,
        chunks,
        top_k=top_k,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )


def validate_or_resolve_columns(
    query: str,
    columns: Sequence[dict[str, Any]],
    *,
    descriptions: Optional[dict[str, str]] = None,
    top_k: int = 5,
    min_score: float = 0.24,
) -> ColumnResolutionResult:
    return _shared_retriever.resolve_columns(
        query,
        columns,
        descriptions=descriptions,
        top_k=top_k,
        min_score=min_score,
    )


def resolve_best_column(
    query: str,
    columns: Sequence[dict[str, Any]],
    *,
    descriptions: Optional[dict[str, str]] = None,
) -> Optional[dict[str, Any]]:
    """Return the single best-matching column dict above threshold, or None."""
    col_list = [c for c in columns if isinstance(c, dict) and c.get("name")]
    if not col_list or not query.strip():
        return None
    res = _shared_retriever.resolve_columns(
        query, col_list, descriptions=descriptions, top_k=3, min_score=0.42
    )
    if not res.matched_columns:
        return None
    best_name = res.matched_columns[0]
    for c in col_list:
        if str(c.get("name")) == best_name:
            return c
    return None


def build_query_scoped_context(
    query: str,
    active_dataset: dict[str, Any],
    history_turns: Sequence[dict[str, Any]],
    *,
    top_k_cols: int = 10,
    top_k_turns: int = 4,
    doc_chunks: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Assemble a compact, query-relevant JSON context dictionary (never raw rows)
    respecting `active_dataset`, top-K schema selection, and relevant turn history.
    """
    schema_cols = list(active_dataset.get("schema") or [])
    ds_id = active_dataset.get("dataset_id")
    ds_ver = active_dataset.get("version")

    selected_cols = retrieve_relevant_schema(query, schema_cols, top_k=top_k_cols)
    turn_chunks = [
        {**t, "dataset_id": ds_id, "dataset_version": ds_ver}
        for t in history_turns
        if isinstance(t, dict)
    ]
    selected_turns = retrieve_relevant_chunks(
        query,
        turn_chunks,
        top_k=top_k_turns,
        dataset_id=ds_id,
        dataset_version=ds_ver,
    )

    out: dict[str, Any] = {
        "dataset_id": ds_id,
        "version": ds_ver,
        "rows": active_dataset.get("rows"),
        "cols": active_dataset.get("cols"),
        "last_topic": active_dataset.get("last_topic"),
        "last_columns": active_dataset.get("last_columns") or [],
        "relevant_schema": [
            {
                "name": c.get("name"),
                "dtype": c.get("dtype"),
                "kind": c.get("kind"),
                "null_count": c.get("null_count", 0),
                "unique_count": c.get("unique_count", 0),
            }
            for c in selected_cols
        ],
        "relevant_history": [
            {
                "turn_index": t.get("turn_index"),
                "question": t.get("question"),
                "answer_summary": t.get("answer_summary"),
                "resolved_columns": t.get("resolved_columns", []),
            }
            for t in selected_turns
        ],
    }

    if doc_chunks:
        selected_docs = retrieve_relevant_chunks(
            query,
            doc_chunks,
            top_k=3,
            dataset_id=ds_id,
            dataset_version=ds_ver,
        )
        out["relevant_docs"] = [
            {"title": d.get("title"), "text": d.get("text")} for d in selected_docs
        ]

    return out
