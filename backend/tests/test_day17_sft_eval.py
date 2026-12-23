"""
Day 17 (Track B) verification tests:
  1. JSONL schema validity for all rows in `analysis_sft.jsonl` and `analysis_sft_eval.jsonl`
  2. Strict zero train/eval leakage across IDs, dataset_ids, and normalized questions
  3. Zero invented metrics, non-causal correlation discipline, and degraded/conflict/HITL invariants
  4. Comparison benchmark vs Day 16 structured outputs
  5. LoRA / QLoRA script CPU `--dry-run` verification without requiring GPU libraries
"""

from __future__ import annotations

import subprocess
import sys

from benchmark_day17_analytics_sft import (
    BACKEND_DIR,
    VALID_CATEGORIES,
    check_non_causal_discipline,
    check_numerical_fidelity,
    load_jsonl,
    run_benchmark,
    validate_sft_splits,
)
from scripts.train_analytics_lora import (
    build_lora_config,
    dry_run_summary,
    format_sft_prompt,
)


def test_sft_dataset_counts_categories_and_disjoint_splits():
    train_rows = load_jsonl(BACKEND_DIR / "data" / "analysis_sft.jsonl")
    eval_rows = load_jsonl(BACKEND_DIR / "data" / "analysis_sft_eval.jsonl")

    assert len(train_rows) >= 24
    assert len(eval_rows) >= 8

    validation = validate_sft_splits(train_rows, eval_rows)
    assert validation["all_valid"] is True
    assert validation["zero_leakage"] is True
    assert validation["train_issues"] == {}
    assert validation["eval_issues"] == {}

    train_cats = {r["category"] for r in train_rows}
    eval_cats = {r["category"] for r in eval_rows}
    assert train_cats == VALID_CATEGORIES
    assert eval_cats == VALID_CATEGORIES


def test_non_causal_and_numerical_fidelity_checks():
    assert (
        check_non_causal_discipline(
            "correlation_non_causal",
            "Pearson r=0.81 shows association only and does not prove causation.",
        )
        is True
    )
    assert (
        check_non_causal_discipline(
            "correlation_non_causal",
            "Discounting clearly causes and drives higher unit sales.",
        )
        is False
    )

    eval_rows = load_jsonl(BACKEND_DIR / "data" / "analysis_sft_eval.jsonl")
    sample = eval_rows[0]
    from app.schemas.analytics_output import (
        GroundedMetric,
        StructuredAnalyticsResponse,
    )

    valid_resp = StructuredAnalyticsResponse.model_validate_json(sample["output"])
    assert check_numerical_fidelity(valid_resp, sample["input"]) is True

    hallucinated = valid_resp.model_copy(
        update={
            "grounded_metrics": [
                GroundedMetric(
                    metric_name="hallucinated_metric",
                    value=999999,
                    source_agent="profiler",
                )
            ]
        }
    )
    assert check_numerical_fidelity(hallucinated, sample["input"]) is False


def test_day17_comparison_benchmark_runs_cleanly():
    report = run_benchmark()
    comp = report["comparison"]

    plain = comp["1_base_plain_prompting"]
    day16 = comp["2_base_plus_day16_structured"]
    gold = comp["3_gold_sft_reference"]

    assert day16["schema_validity_rate"] == 1.0
    assert day16["schema_validity_rate"] > plain["schema_validity_rate"]
    assert day16["numerical_fidelity_rate"] >= plain["numerical_fidelity_rate"]
    assert gold["schema_validity_rate"] == 1.0
    assert gold["numerical_fidelity_rate"] == 1.0
    assert gold["non_causal_discipline_rate"] == 1.0
    assert gold["limitation_and_hitl_rate"] == 1.0


def test_lora_script_dry_run_on_cpu():
    train_path = BACKEND_DIR / "data" / "analysis_sft.jsonl"
    eval_path = BACKEND_DIR / "data" / "analysis_sft_eval.jsonl"
    train_rows = load_jsonl(train_path)

    prompt = format_sft_prompt(train_rows[0])
    assert "### Instruction:" in prompt
    assert "### Input:" in prompt
    assert "### Response:" in prompt

    lora_cfg = build_lora_config(r=8, lora_alpha=16, lora_dropout=0.05)
    assert lora_cfg["r"] == 8
    assert lora_cfg["lora_alpha"] == 16
    assert lora_cfg["lora_dropout"] == 0.05

    summary = dry_run_summary(
        train_file=train_path,
        eval_file=eval_path,
        output_dir=BACKEND_DIR / "artifacts" / "analytics_lora_adapter",
        base_model="Qwen/Qwen2.5-3B-Instruct",
        use_qlora=True,
    )
    assert summary["dry_run"] is True
    assert summary["train_examples"] >= 24
    assert summary["eval_examples"] >= 8
    assert summary["disjoint_splits"] is True

    proc = subprocess.run(
        [
            sys.executable,
            str(BACKEND_DIR / "scripts" / "train_analytics_lora.py"),
            "--dry-run",
            "--use-qlora",
        ],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
