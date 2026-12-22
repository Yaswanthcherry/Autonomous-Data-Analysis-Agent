"""
Query Router — classifies a natural-language question into one of three tiers:

  FAST_QUERY    — simple stat/retrieval answerable in <100ms with Pandas
  ANALYSIS      — EDA/statistical questions needing the analysis results
  DEEP_ANALYSIS — ML, prediction, causal "why" questions needing full pipeline

The router is purely keyword/pattern-based (no LLM) so it adds zero latency.
"""

from __future__ import annotations

import re
from enum import Enum

from loguru import logger


class QueryRoute(str, Enum):
    FAST_QUERY = "FAST_QUERY"
    ANALYSIS = "ANALYSIS"
    DEEP_ANALYSIS = "DEEP_ANALYSIS"


# ── Tier keywords ──────────────────────────────────────────────────────────────

# FAST_QUERY: simple aggregations, shape, value lookups, dtypes
_FAST_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bhow many (rows|columns|records|samples|entries|observations)\b",
        r"\brow count\b",
        r"\bcolumn count\b",
        r"\bshape\b",
        r"\bsize\b",
        r"\bwhat (are|is) the (columns?|fields?|variables?|features?)\b",
        r"\bwhat columns\b",
        r"\blist (the |all )?(columns?|fields?|variables?|features?)\b",
        r"\bcolumn names?\b",
        r"\bmean\b.*\bof\b",
        r"\baverage\b.*\bof\b",
        r"\baverage\b",  # "What is the average salary?" — no 'of' required
        r"\bof\b.*\bmean\b",
        r"\bof\b.*\baverage\b",
        r"\bmin(imum)?\b.*\bof\b",
        r"\bmax(imum)?\b.*\bof\b",
        r"\bof\b.*\bmin(imum)?\b",
        r"\bof\b.*\bmax(imum)?\b",
        r"\bmedian\b",
        r"\bsum\b.*\bof\b",
        r"\bof\b.*\bsum\b",
        r"\bcount\b.*\bnull(s)?\b",
        r"\bmissing values?\b",
        r"\bnull(s)?\b",
        r"\bunique values?\b",
        r"\bdata type(s)?\b",
        r"\bdtype(s)?\b",
        r"\bvalue counts?\b",
        r"\bfrequency\b",
        r"\bfirst \d+ rows?\b",
        r"\blast \d+ rows?\b",
        r"\bsample\b",
        r"\bhead\b",
        r"\btail\b",
        r"\bhow much memory\b",
        r"\bduplicate(s)?\b",
        r"\bstandard deviation\b",
        r"\bstd\b",
        r"\brange\b.*\bof\b",
        r"\bpercentile\b",
        r"\bquartile\b",
        r"\bmin.*max\b",
    ]
]

# DEEP_ANALYSIS: ML, predictions, causal questions
_DEEP_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bpredict\b",
        r"\bforecast\b",
        r"\bmodel\b",
        r"\bmachine learning\b",
        r"\bml\b",
        r"\bclassif(y|ication)\b",
        r"\bregress(ion)?\b",
        r"\bcluster(ing)?\b",
        r"\bfeature importance\b",
        r"\baccuracy\b",
        r"\bf1.?score\b",
        r"\broc.?auc\b",
        r"\brmse\b",
        r"\bwhy (is|are|does|do)\b",
        r"\bwhat causes?\b",
        r"\bcausal\b",
        r"\bdriver(s)?\b",
        r"\broot cause\b",
        r"\boptimiz(e|ation)\b",
        r"\banomaly detection\b",
        r"\bdetect anomalies\b",
        r"\boutlier detection\b",
        r"\btime.?series\b",
        r"\bseasonality\b",
        r"\btrend(s)?\b",
        r"\bdeep (dive|analysis)\b",
        r"\bcomprehensive analysis\b",
        r"\bfull analysis\b",
        r"\bbest model\b",
        r"\btrain(ing)?\b.*\bmodel\b",
        r"\bmodel.*\btrain(ing)?\b",
        r"\broot cause(s)?\b",
        r"\bcauses? of\b",
    ]
]

# ANALYSIS: EDA, distributions, correlations, patterns
_ANALYSIS_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bcorrelat(ion|ed|es)?\b",
        r"\bdistribution\b",
        r"\bskew(ness|ed)?\b",
        r"\boutlier(s)?\b",
        r"\banomal(y|ies|ous)\b",
        r"\beda\b",
        r"\bexplorat(ory|ion)\b",
        r"\bpattern(s)?\b",
        r"\binsight(s)?\b",
        r"\bfinding(s)?\b",
        r"\bsummary\b",
        r"\bprofile\b",
        r"\bstatistic(s|al)?\b",
        r"\banalyz(e|ing|ed|sis)\b",
        r"\bhigh cardinality\b",
        r"\bclass imbalance\b",
        r"\bclass balance\b",
        r"\brelationship(s)?\b",
        r"\bassociation(s)?\b",
        r"\bcompare\b",
        r"\bvisuali[sz](e|ation|ations)?\b",
        r"\bchart(s)?\b",
        r"\bgraph(s)?\b",
        r"\bplot(s)?\b",
        r"\bheatmap\b",
        r"\bbusiness insight(s)?\b",
        r"\brecommend(ation|s)?\b",
    ]
]


class QueryRouter:
    """
    Classifies a question string into a QueryRoute.

    Decision hierarchy (evaluated in order):
      1. DEEP_ANALYSIS  — ML/causal patterns trump everything
      2. FAST_QUERY     — simple stat/shape patterns
      3. ANALYSIS       — EDA/statistical patterns
      4. ANALYSIS       — default (no pattern matched → assume statistical)
    """

    def route(self, question: str) -> QueryRoute:
        q = question.strip()

        # 1. Deep patterns win over all others
        for pattern in _DEEP_PATTERNS:
            if pattern.search(q):
                route = QueryRoute.DEEP_ANALYSIS
                logger.debug(
                    f"[router] DEEP_ANALYSIS  matched='{pattern.pattern[:40]}'"
                    f"  q='{q[:60]}'"
                )
                return route

        # 2. Fast patterns
        for pattern in _FAST_PATTERNS:
            if pattern.search(q):
                route = QueryRoute.FAST_QUERY
                logger.debug(
                    f"[router] FAST_QUERY     matched='{pattern.pattern[:40]}'"
                    f"  q='{q[:60]}'"
                )
                return route

        # 3. Analysis patterns
        for pattern in _ANALYSIS_PATTERNS:
            if pattern.search(q):
                route = QueryRoute.ANALYSIS
                logger.debug(
                    f"[router] ANALYSIS       matched='{pattern.pattern[:40]}'"
                    f"  q='{q[:60]}'"
                )
                return route

        # 4. Default — treat unknown as ANALYSIS (safer than FAST, cheaper than DEEP)
        logger.debug(f"[router] ANALYSIS (default)  q='{q[:60]}'")
        return QueryRoute.ANALYSIS

    def explain(self, question: str) -> dict:
        """Return route + matched pattern for debugging / tests."""
        route = self.route(question)
        matched = None

        pool = (
            _DEEP_PATTERNS
            if route == QueryRoute.DEEP_ANALYSIS
            else (
                _FAST_PATTERNS if route == QueryRoute.FAST_QUERY else _ANALYSIS_PATTERNS
            )
        )
        for pattern in pool:
            if pattern.search(question):
                matched = pattern.pattern
                break

        return {"route": route, "matched_pattern": matched, "question": question}
