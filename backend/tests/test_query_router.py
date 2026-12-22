"""
Tests for QueryRouter — verifies correct tier classification for a broad set of questions.
No external services required — pure Python, zero I/O.
"""

import pytest
from services.query_router import QueryRouter, QueryRoute

router = QueryRouter()


# ── FAST_QUERY classification ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "question",
    [
        "How many rows are in this dataset?",
        "How many columns?",
        "What is the shape of the data?",
        "What are the column names?",
        "List all features",
        "What columns does this dataset have?",
        "What is the mean of age?",
        "What is the average salary?",
        "What is the minimum value of price?",
        "Show me the maximum of revenue",
        "What is the median income?",
        "What is the sum of sales?",
        "How many missing values are there?",
        "Count of nulls",
        "Show missing values",
        "What are the data types?",
        "Show dtypes",
        "How many unique values in category?",
        "Show unique values",
        "What is the standard deviation of score?",
        "Show me the first 5 rows",
        "How many duplicate rows?",
        "How much memory does this use?",
        "Value counts of status",
        "Show the size of the dataset",
    ],
)
def test_fast_query_classification(question):
    assert (
        router.route(question) == QueryRoute.FAST_QUERY
    ), f"Expected FAST_QUERY for: '{question}'"


# ── DEEP_ANALYSIS classification ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "question",
    [
        "Can you predict churn?",
        "Forecast next month's sales",
        "Train a classification model",
        "What is the best model?",
        "Show me feature importance",
        "What is the accuracy of the model?",
        "Why is churn so high?",
        "What causes customer attrition?",
        "Run a regression analysis",
        "Cluster the customers",
        "Detect anomalies in the data",
        "Perform time series forecasting",
        "What are the root causes of low revenue?",
        "Do a deep analysis",
        "Give me a comprehensive analysis",
        "What's the F1 score?",
        "Show RMSE and MAE",
        "Optimize the model",
    ],
)
def test_deep_analysis_classification(question):
    assert (
        router.route(question) == QueryRoute.DEEP_ANALYSIS
    ), f"Expected DEEP_ANALYSIS for: '{question}'"


# ── ANALYSIS classification ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "question",
    [
        "What patterns are there?",
        "Show me the correlation between features",
        "What is the distribution of age?",
        "Are there any outliers?",
        "Give me insights about the data",
        "What are the findings?",
        "Show me the statistical summary",
        "What does the EDA reveal?",
        "Are there class imbalances?",
        "What are the business insights?",
        "Show me any anomalies found",
        "What are the key recommendations?",
        "Is there high cardinality in any column?",
        "Show me a chart of the data",
        "What is skewed?",
        "What is the relationship between age and income?",
    ],
)
def test_analysis_classification(question):
    assert (
        router.route(question) == QueryRoute.ANALYSIS
    ), f"Expected ANALYSIS for: '{question}'"


# ── Default (unknown) falls back to ANALYSIS ──────────────────────────────────


def test_default_route_is_analysis():
    assert router.route("Hello there") == QueryRoute.ANALYSIS
    assert router.route("???") == QueryRoute.ANALYSIS
    assert router.route("Tell me something interesting") == QueryRoute.ANALYSIS


# ── DEEP wins over FAST when both patterns could match ────────────────────────


def test_deep_wins_over_fast_on_conflict():
    # Explicitly contains a deep pattern alongside a count question
    assert router.route("predict how many churn next month") == QueryRoute.DEEP_ANALYSIS
    assert router.route("what is the best model accuracy") == QueryRoute.DEEP_ANALYSIS


# ── explain() returns structured output ───────────────────────────────────────


def test_explain_includes_matched_pattern():
    result = router.explain("How many rows?")
    assert result["route"] == QueryRoute.FAST_QUERY
    assert result["matched_pattern"] is not None
    assert result["question"] == "How many rows?"


def test_explain_deep_analysis():
    result = router.explain("Predict sales for next quarter")
    assert result["route"] == QueryRoute.DEEP_ANALYSIS
    assert "predict" in result["matched_pattern"].lower()


# ── Case insensitivity ─────────────────────────────────────────────────────────


def test_case_insensitive():
    assert router.route("HOW MANY ROWS?") == QueryRoute.FAST_QUERY
    assert router.route("PREDICT CHURN") == QueryRoute.DEEP_ANALYSIS
    assert router.route("Show CORRELATION matrix") == QueryRoute.ANALYSIS


# ── Empty / whitespace ─────────────────────────────────────────────────────────


def test_empty_string_defaults_to_analysis():
    assert router.route("") == QueryRoute.ANALYSIS
    assert router.route("   ") == QueryRoute.ANALYSIS
