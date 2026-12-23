"""
GPU-Optional LoRA / QLoRA SFT Training Script for Analytics Synthesis (Day 17).

Loads `backend/data/analysis_sft.jsonl` (train) and `backend/data/analysis_sft_eval.jsonl`
(disjoint eval), enforces train/eval split isolation, formats prompts cleanly, configures
`LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, ...)` with optional 4-bit QLoRA
(`--use-qlora`), and saves trained adapters to `backend/artifacts/analytics_lora_adapter/`.

Supports `--dry-run` on CPU with zero GPU library requirements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from benchmark_day17_analytics_sft import (  # noqa: E402
    load_jsonl,
    validate_sft_splits,
)

DEFAULT_TRAIN_FILE = BACKEND_DIR / "data" / "analysis_sft.jsonl"
DEFAULT_EVAL_FILE = BACKEND_DIR / "data" / "analysis_sft_eval.jsonl"
DEFAULT_OUTPUT_DIR = BACKEND_DIR / "artifacts" / "analytics_lora_adapter"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def format_sft_prompt(row: dict[str, Any]) -> str:
    """Format a single JSONL record into deterministic SFT instruction text."""
    input_json = (
        json.dumps(row["input"], ensure_ascii=False)
        if isinstance(row["input"], dict)
        else str(row["input"])
    )
    return (
        f"### Instruction:\n{row['instruction']}\n\n"
        f"### Input:\n{input_json}\n\n"
        f"### Response:\n{row['output']}"
    )


def build_lora_config(
    *,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> Any:
    """
    Construct `peft.LoraConfig` when `peft` is installed, or a structured
    dry-run spec dict when executing on a lightweight CPU-only environment.
    """
    cfg_kwargs = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(DEFAULT_TARGET_MODULES),
    }
    try:
        from peft import LoraConfig  # type: ignore

        return LoraConfig(**cfg_kwargs).to_dict()
    except ImportError:
        return {**cfg_kwargs, "peft_installed": False}


def dry_run_summary(
    *,
    train_file: Path,
    eval_file: Path,
    output_dir: Path,
    base_model: str,
    use_qlora: bool,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> dict[str, Any]:
    train_rows = load_jsonl(train_file)
    eval_rows = load_jsonl(eval_file)
    validation = validate_sft_splits(train_rows, eval_rows)
    if not validation["all_valid"]:
        raise ValueError(f"SFT dataset validation failed: {validation}")

    formatted_train = [format_sft_prompt(r) for r in train_rows]
    formatted_eval = [format_sft_prompt(r) for r in eval_rows]
    lora_cfg = build_lora_config(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)

    return {
        "dry_run": True,
        "base_model": base_model,
        "use_qlora": use_qlora,
        "output_dir": str(output_dir),
        "train_examples": len(formatted_train),
        "eval_examples": len(formatted_eval),
        "disjoint_splits": validation["zero_leakage"],
        "lora_config": lora_cfg,
        "sample_prompt_chars": len(formatted_train[0]) if formatted_train else 0,
    }


def run_training(args: argparse.Namespace) -> None:
    if args.dry_run:
        summary = dry_run_summary(
            train_file=Path(args.train_file),
            eval_file=Path(args.eval_file),
            output_dir=Path(args.output_dir),
            base_model=args.base_model,
            use_qlora=args.use_qlora,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        print(json.dumps(summary, indent=2, default=str))
        return

    try:
        import torch  # type: ignore
        from datasets import Dataset  # type: ignore
        from peft import LoraConfig  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GPU LoRA training requires: pip install torch transformers datasets "
            "peft trl accelerate (plus bitsandbytes for --use-qlora)."
        ) from exc

    train_rows = load_jsonl(Path(args.train_file))
    eval_rows = load_jsonl(Path(args.eval_file))
    validation = validate_sft_splits(train_rows, eval_rows)
    if not validation["all_valid"]:
        raise ValueError(f"SFT dataset validation failed: {validation}")

    train_ds = Dataset.from_list([{"text": format_sft_prompt(r)} for r in train_rows])
    eval_ds = Dataset.from_list([{"text": format_sft_prompt(r)} for r in eval_rows])

    quant_config = None
    if args.use_qlora:
        from transformers import BitsAndBytesConfig  # type: ignore

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DEFAULT_TARGET_MODULES),
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
        max_length=args.max_seq_length,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved LoRA adapter artifacts to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Day 17 LoRA/QLoRA fine-tuning for grounded analytics synthesis"
    )
    parser.add_argument("--train-file", default=str(DEFAULT_TRAIN_FILE))
    parser.add_argument("--eval-file", default=str(DEFAULT_EVAL_FILE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--use-qlora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
