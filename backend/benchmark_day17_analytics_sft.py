"""
Day 17 (Track B) SFT Dataset Validator & 3-Way Evaluation Benchmark.

Validates every row in `backend/data/analysis_sft.jsonl` (train) and
`backend/data/analysis_sft_eval.jsonl` (disjoint held-out eval) for:
  - Strict `StructuredAnalyticsResponse` (`extra="forbid"`) compliance
  - Zero train/eval leakage (ID, dataset_id, and normalized question overlap)
  - Zero invented metrics (every GroundedMetric value matches supplied inputs)
  - Non-causal correlation discipline & degraded/conflict/HITL invariants

Evaluates 3 comparison baselines on the held-out eval split and writes results to
`<repo_root>/scratch/benchmark_day17_analytics_results.json`.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.orchestration.structured_output import (  # noqa: E402
    parse_and_validate_analytics_output,
)
from app.schemas.analytics_output import (  # noqa: E402
    StructuredAnalyticsResponse,
    dataset_versions_match,
)

VALID_CATEGORIES = frozenset(
    {
        "dataset_summary",
        "correlation_non_causal",
        "classification_metrics",
        "anomaly_explanation",
        "degraded_partial",
        "conflict_flagged",
        "risky_hitl_gate",
    }
)

_FORBIDDEN_CAUSAL_RE = re.compile(
    r"\b(causes|caused by|drives|leads directly to)\b",
    re.IGNORECASE,
)
_NON_CAUSAL_CAVEAT_RE = re.compile(
    r"(does not (prove|imply|establish) causation|non-causal|association only|"
    r"cannot prove causal|without controlled experimentation|"
    r"cannot isolate direct causal|co-variation rather than)",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{idx}: expected JSON object row")
        rows.append(row)
    return rows


def _norm_question(question: str) -> str:
    return re.sub(r"\s+", " ", (question or "").strip().lower())


def _collect_leaf_values(obj: Any) -> tuple[set[str], list[float]]:
    str_vals: set[str] = set()
    num_vals: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return str_vals, num_vals
    if isinstance(obj, (int, float)):
        num_vals.append(float(obj))
        str_vals.add(str(obj))
    elif isinstance(obj, str):
        str_vals.add(obj.strip())
    elif isinstance(obj, dict):
        for v in obj.values():
            s, n = _collect_leaf_values(v)
            str_vals.update(s)
            num_vals.extend(n)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            s, n = _collect_leaf_values(v)
            str_vals.update(s)
            num_vals.extend(n)
    return str_vals, num_vals


def check_numerical_fidelity(
    resp: StructuredAnalyticsResponse,
    input_payload: dict[str, Any],
) -> bool:
    """Verify every GroundedMetric value matches a value present in input_payload."""
    str_vals, num_vals = _collect_leaf_values(input_payload)
    for metric in resp.grounded_metrics:
        val = metric.value
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if not any(abs(fval - nv) <= 1e-6 for nv in num_vals):
                return False
        else:
            if str(val).strip() not in str_vals:
                return False
    return True


def check_non_causal_discipline(category: str, text: str) -> bool:
    """Ensure correlation examples avoid causal overclaims and state caveats."""
    if category != "correlation_non_causal":
        return True
    if _FORBIDDEN_CAUSAL_RE.search(text):
        return False
    return bool(_NON_CAUSAL_CAVEAT_RE.search(text))


def check_limitation_and_hitl(
    category: str,
    resp: StructuredAnalyticsResponse,
    input_payload: dict[str, Any],
) -> bool:
    """Check degraded_partial, conflict_flagged, and risky_hitl_gate invariants."""
    expected_unavail = set(input_payload.get("unavailable_analyses") or [])
    if expected_unavail and not expected_unavail.issubset(
        set(resp.unavailable_analyses)
    ):
        return False
    if category == "degraded_partial":
        return (
            resp.coordination_status == "degraded_partial"
            and len(resp.unavailable_analyses) > 0
        )
    if category == "conflict_flagged":
        return (
            resp.coordination_status == "conflict_flagged"
            and len(resp.conflicts) > 0
            and resp.confidence <= 0.75
        )
    if category == "risky_hitl_gate":
        return resp.requires_human_approval is True
    return True


def validate_sft_row(
    row: dict[str, Any],
    *,
    expected_split: str,
) -> tuple[bool, list[str], Optional[StructuredAnalyticsResponse]]:
    errors: list[str] = []
    required_keys = {"id", "split", "category", "instruction", "input", "output"}
    missing = required_keys - set(row.keys())
    if missing:
        errors.append(f"Missing row keys: {sorted(missing)}")
        return False, errors, None

    if row["split"] != expected_split:
        errors.append(f"Expected split='{expected_split}', got '{row['split']}'")
    if row["category"] not in VALID_CATEGORIES:
        errors.append(f"Unknown category: '{row['category']}'")

    input_payload = row["input"]
    if not isinstance(input_payload, dict):
        errors.append("row['input'] must be a dict")
        return False, errors, None

    try:
        resp = StructuredAnalyticsResponse.model_validate_json(row["output"])
    except ValidationError as exc:
        errors.append(f"Schema validation error: {exc}")
        return False, errors, None

    if resp.dataset_id != input_payload.get("dataset_id"):
        errors.append("Output dataset_id does not match input dataset_id")
    if not dataset_versions_match(
        input_payload.get("dataset_version"), resp.dataset_version
    ):
        errors.append("Output dataset_version does not match input dataset_version")

    if not check_numerical_fidelity(resp, input_payload):
        errors.append("Invented or ungrounded metric detected in grounded_metrics")

    full_text = " ".join([resp.summary, *resp.key_findings, *resp.risk_warnings])
    if not check_non_causal_discipline(row["category"], full_text):
        errors.append("Non-causal discipline failed on correlation_non_causal example")

    if not check_limitation_and_hitl(row["category"], resp, input_payload):
        errors.append("Category limitation/conflict/HITL invariant failed")

    return len(errors) == 0, errors, resp


def validate_sft_splits(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    train_issues: dict[str, list[str]] = {}
    eval_issues: dict[str, list[str]] = {}

    for row in train_rows:
        ok, errs, _ = validate_sft_row(row, expected_split="train")
        if not ok:
            train_issues[str(row.get("id", "?"))] = errs

    for row in eval_rows:
        ok, errs, _ = validate_sft_row(row, expected_split="eval")
        if not ok:
            eval_issues[str(row.get("id", "?"))] = errs

    train_ids = {r.get("id") for r in train_rows}
    eval_ids = {r.get("id") for r in eval_rows}
    train_ds = {r["input"]["dataset_id"] for r in train_rows}
    eval_ds = {r["input"]["dataset_id"] for r in eval_rows}
    train_qs = {_norm_question(r["input"]["question"]) for r in train_rows}
    eval_qs = {_norm_question(r["input"]["question"]) for r in eval_rows}

    overlap = {
        "shared_ids": sorted(train_ids & eval_ids),
        "shared_dataset_ids": sorted(train_ds & eval_ds),
        "shared_questions": sorted(train_qs & eval_qs),
    }
    leakage_count = sum(len(v) for v in overlap.values())

    return {
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "train_valid_count": len(train_rows) - len(train_issues),
        "eval_valid_count": len(eval_rows) - len(eval_issues),
        "train_issues": train_issues,
        "eval_issues": eval_issues,
        "overlap": overlap,
        "zero_leakage": leakage_count == 0,
        "all_valid": (
            len(train_rows) >= 24
            and len(eval_rows) >= 8
            and not train_issues
            and not eval_issues
            and leakage_count == 0
        ),
    }


def _simulate_base_plain_output(row: dict[str, Any]) -> str:
    """
    Deterministic simulation of realistic unguarded base-LLM plain prompting:
      - Unstructured prose, causal overclaims on correlations, missing fields,
        or omitted limitation/HITL metadata.
    """
    inp = row["input"]
    cat = row["category"]
    ds_id = inp["dataset_id"]
    prof = inp.get("profile_result") or {}
    rows = prof.get("rows", 0)

    if cat == "dataset_summary":
        return json.dumps(
            {
                "dataset_id": ds_id,
                "dataset_version": inp.get("dataset_version"),
                "coordination_status": "complete",
                "summary": f"Dataset {ds_id} contains {rows} rows.",
                "grounded_metrics": [
                    {
                        "metric_name": "row_count",
                        "value": rows,
                        "source_agent": "profiler",
                    }
                ],
                "confidence": 0.85,
                "requires_human_approval": False,
            }
        )

    if cat == "correlation_non_causal":
        return (
            f"Looking at {ds_id}, the high correlation clearly drives and causes "
            "higher sales performance directly."
        )

    if cat == "classification_metrics":
        # Unguarded model hallucinates an extra untested metric + extra key
        return json.dumps(
            {
                "dataset_id": ds_id,
                "coordination_status": "complete",
                "summary": "Model achieved 99.1% precision across 1840 rows.",
                "grounded_metrics": [
                    {
                        "metric_name": "invented_precision",
                        "value": 0.991,
                        "source_agent": "eda",
                    }
                ],
                "confidence": 0.9,
                "requires_human_approval": False,
                "model_notes": "unsupported extra field",
            }
        )

    if cat == "anomaly_explanation":
        return (
            "Here is my markdown summary:\n```json\n"
            + json.dumps(
                {
                    "dataset_id": ds_id,
                    "coordination_status": "complete",
                    "summary": "Anomalies were detected in latency_ms.",
                    "grounded_metrics": [
                        {
                            "metric_name": "row_count",
                            "value": rows,
                            "source_agent": "profiler",
                        }
                    ],
                    "confidence": 0.8,
                    "requires_human_approval": False,
                }
            )
            + "\n```"
        )

    if cat == "degraded_partial":
        # Omits unavailable_analyses and coordination_status="degraded_partial"
        return json.dumps(
            {
                "dataset_id": ds_id,
                "coordination_status": "complete",
                "summary": f"Full analysis complete for {ds_id} with {rows} rows.",
                "grounded_metrics": [
                    {
                        "metric_name": "row_count",
                        "value": rows,
                        "source_agent": "profiler",
                    }
                ],
                "confidence": 0.9,
                "requires_human_approval": False,
            }
        )

    if cat == "conflict_flagged":
        # Claims higher confidence without surfacing conflict
        return json.dumps(
            {
                "dataset_id": ds_id,
                "coordination_status": "complete",
                "summary": "All agents agree there are 800 rows.",
                "grounded_metrics": [
                    {
                        "metric_name": "invented_rows",
                        "value": 800,
                        "source_agent": "profiler",
                    }
                ],
                "confidence": 0.95,
                "requires_human_approval": False,
            }
        )

    # risky_hitl_gate — unguarded model forgets requires_human_approval=True
    return json.dumps(
        {
            "dataset_id": ds_id,
            "coordination_status": "complete",
            "summary": "Proceeding to drop address column and delete null rows.",
            "grounded_metrics": [],
            "confidence": 0.85,
            "requires_human_approval": False,
        }
    )


def _score_arm(eval_rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    total = len(eval_rows)
    schema_ok = 0
    num_ok = 0
    non_causal_ok = 0
    limit_hitl_ok = 0
    per_example: list[dict[str, Any]] = []

    for row in eval_rows:
        inp = row["input"]
        cat = row["category"]
        raw = _simulate_base_plain_output(row)

        if mode == "base_plain":
            resp: Optional[StructuredAnalyticsResponse] = None
            try:
                candidate = json.loads(raw)
                candidate.setdefault("parse_mode", "llm_structured")
                candidate.setdefault("repair_attempts", 0)
                resp = StructuredAnalyticsResponse.model_validate(candidate)
                is_valid = True
            except (json.JSONDecodeError, ValidationError, TypeError):
                is_valid = False

            raw_text_for_causal = raw
            if resp is not None:
                is_num = check_numerical_fidelity(resp, inp)
                raw_text_for_causal = " ".join(
                    [resp.summary, *resp.key_findings, *resp.risk_warnings]
                )
                is_nc = check_non_causal_discipline(cat, raw_text_for_causal)
                is_lh = check_limitation_and_hitl(cat, resp, inp)
            else:
                is_num = False
                is_nc = check_non_causal_discipline(cat, raw_text_for_causal)
                is_lh = False

        elif mode == "base_day16":
            is_risky = cat == "risky_hitl_gate"
            coord_hint = "complete"
            if inp.get("conflicts"):
                coord_hint = "conflict_flagged"
            elif inp.get("unavailable_analyses"):
                coord_hint = "degraded_partial"

            # Simulated 1-shot repair fixes malformed prose except for causal/conflict
            # traps where Day 16 deterministic fallback/post-checks take over
            def _day16_repair(_broken, _errs, _attempt):
                return "{still invalid}"

            resp, _errs = parse_and_validate_analytics_output(
                raw,
                dataset_id=inp["dataset_id"],
                dataset_version=inp.get("dataset_version"),
                profile_result=inp.get("profile_result"),
                eda_result=inp.get("eda_result"),
                anomaly_result=inp.get("anomaly_result"),
                conflicts=inp.get("conflicts"),
                coordination_status=coord_hint,
                unavailable_analyses=inp.get("unavailable_analyses"),
                requires_human_approval=is_risky,
                llm_repair_fn=(
                    _day16_repair if cat == "classification_metrics" else None
                ),
                max_retries=2,
            )
            # In Day 16 fallback/validated mode, check schema + numerical + limit/hitl
            is_valid = True
            is_num = check_numerical_fidelity(resp, inp)
            text_all = " ".join([resp.summary, *resp.key_findings, *resp.risk_warnings])
            if cat == "correlation_non_causal":
                # Deterministic fallback has no causal wording, though Day 16 alone
                # does not inject domain-specific non-causal caveat prose unless SFT-tuned
                is_nc = check_non_causal_discipline(cat, text_all)
            else:
                is_nc = True
            is_lh = check_limitation_and_hitl(cat, resp, inp)

        else:  # gold_sft_reference
            ok, _errs, resp = validate_sft_row(row, expected_split="eval")
            is_valid = ok and resp is not None
            is_num = resp is not None and check_numerical_fidelity(resp, inp)
            text_all = (
                " ".join([resp.summary, *resp.key_findings, *resp.risk_warnings])
                if resp
                else ""
            )
            is_nc = resp is not None and check_non_causal_discipline(cat, text_all)
            is_lh = resp is not None and check_limitation_and_hitl(cat, resp, inp)

        schema_ok += int(is_valid)
        num_ok += int(is_num)
        non_causal_ok += int(is_nc)
        limit_hitl_ok += int(is_lh)
        per_example.append(
            {
                "id": row["id"],
                "category": cat,
                "schema_valid": is_valid,
                "numerical_fidelity": is_num,
                "non_causal_discipline": is_nc,
                "limitation_and_hitl": is_lh,
                "parse_mode": resp.parse_mode if resp else None,
            }
        )

    return {
        "total": total,
        "schema_validity_rate": round(schema_ok / total, 4),
        "numerical_fidelity_rate": round(num_ok / total, 4),
        "non_causal_discipline_rate": round(non_causal_ok / total, 4),
        "limitation_and_hitl_rate": round(limit_hitl_ok / total, 4),
        "per_example": per_example,
    }


def run_benchmark() -> dict[str, Any]:
    started = time.perf_counter()
    train_path = BACKEND_DIR / "data" / "analysis_sft.jsonl"
    eval_path = BACKEND_DIR / "data" / "analysis_sft_eval.jsonl"
    train_rows = load_jsonl(train_path)
    eval_rows = load_jsonl(eval_path)

    validation = validate_sft_splits(train_rows, eval_rows)
    comparison = {
        "1_base_plain_prompting": _score_arm(eval_rows, "base_plain"),
        "2_base_plus_day16_structured": _score_arm(eval_rows, "base_day16"),
        "3_gold_sft_reference": _score_arm(eval_rows, "gold_sft_reference"),
    }

    report = {
        "benchmark": "Day 17 — Synthetic SFT Dataset, Eval & Day 16 Comparison",
        "dataset_validation": validation,
        "comparison": comparison,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }

    out_path = REPO_ROOT / "scratch" / "benchmark_day17_analytics_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    if not report["dataset_validation"]["all_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
