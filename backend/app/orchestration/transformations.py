"""
Safe, versioned dataset transformations and risky-action detection.

All state-mutating operations read from `active_file_path`, operate on a copy
(`df.copy()`), and write to a new versioned file — NEVER mutating or
overwriting the original uploaded dataset.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from loguru import logger

from app.memory.analysis_memory import AnalysisMemory

# Sensitive column name patterns for export gating
_SENSITIVE_COL_PATTERNS = re.compile(
    r"(email|phone|ssn|social_security|password|secret|token|"
    r"address|dob|birth|salary|income|credit|card|name)",
    re.IGNORECASE,
)

# Risky intent regexes
_DROP_COL_RE = re.compile(
    r"\b(drop|remove|delete)\b.*\b(col|column|columns|feature|features)\b"
    r"|\b(drop|remove|delete)\s+`?([a-zA-Z0-9_]+)`?",
    re.IGNORECASE,
)
_DROP_ROW_RE = re.compile(
    r"\b(drop|remove|delete|filter out|purge)\b.*\b"
    r"(row|rows|record|records|null|nulls|missing|na|nan|duplicate|duplicates|outlier|outliers)\b"
    r"|\bclean\s+(the\s+)?(dataset|data|missing|duplicates)\b",
    re.IGNORECASE,
)
_OVERWRITE_RE = re.compile(
    r"\b(overwrite|replace|mutate|modify\s+in\s+place|save\s+over)\b.*"
    r"\b(original|dataset|file|source)\b"
    r"|\boverwrite\b",
    re.IGNORECASE,
)
_ML_TRAIN_RE = re.compile(
    r"\b(train|retrain|fit|run)\b.*\b"
    r"(ml|machine\s+learning|model|models|xgboost|lightgbm|random\s+forest|"
    r"classifier|regressor|automl)\b"
    r"|\b(run|start|execute)\s+(expensive\s+)?(model\s+)?training\b",
    re.IGNORECASE,
)
_EXPORT_RE = re.compile(
    r"\b(export|dump|extract|download)\b.*\b"
    r"(data|dataset|csv|json|xlsx|excel|pii|sensitive|records|rows|table)\b"
    r"|\bexport\s+(the\s+)?(cleaned\s+)?(dataset|data|csv|table)\b",
    re.IGNORECASE,
)


def load_dataframe(file_path: str, file_type: Optional[str] = None) -> pd.DataFrame:
    """Load a dataset from disk into a fresh DataFrame."""
    ext = (file_type or Path(file_path).suffix.lstrip(".")).lower()
    if ext == "csv":
        return pd.read_csv(file_path)
    if ext in ("xlsx", "xls"):
        return pd.read_excel(file_path)
    if ext == "json":
        return pd.read_json(file_path)
    raise ValueError(f"Unsupported dataset format: '{ext}'")


def save_versioned_dataframe(
    df: pd.DataFrame,
    original_file_path: str,
    dataset_id: str,
    next_version: int,
) -> str:
    """
    Save `df` to a new versioned copy next to `original_file_path`
    (inside a `versions/` subdirectory). Never overwrites the original file.
    """
    orig = Path(original_file_path)
    versions_dir = orig.parent / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    ext = orig.suffix.lower() or ".csv"
    safe_ds_id = re.sub(r"[^a-zA-Z0-9_-]", "_", dataset_id or orig.stem)
    versioned_path = versions_dir / f"{safe_ds_id}_v{next_version}{ext}"

    if ext == ".csv":
        df.to_csv(versioned_path, index=False)
    elif ext in (".xlsx", ".xls"):
        df.to_excel(versioned_path, index=False)
    elif ext == ".json":
        df.to_json(versioned_path, orient="records", indent=2)
    else:
        versioned_path = versions_dir / f"{safe_ds_id}_v{next_version}.csv"
        df.to_csv(versioned_path, index=False)

    logger.info(
        f"[versioning] Saved v{next_version} copy ({df.shape[0]}x{df.shape[1]}) "
        f"to {versioned_path} (original preserved at {original_file_path})"
    )
    return str(versioned_path)


def detect_risky_operation(
    question: str,
    schema_columns: list[dict[str, Any]],
    row_count: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """
    Inspect a user request and determine if it requires a Human-in-the-Loop
    approval gate before execution.

    Returns a structured `proposed_action` dict if risky, or None if read-only.
    """
    q = (question or "").strip()
    if not q:
        return None

    matched_cols = AnalysisMemory.match_columns_in_text(q, schema_columns)

    # 1. Overwrite attempt (highest severity — always converted to versioned copy)
    if _OVERWRITE_RE.search(q):
        return {
            "action_type": "overwrite_dataset",
            "risk_category": "overwrite_dataset",
            "risk_level": "high",
            "description": (
                "Modify dataset and save output as a new versioned copy "
                "(original dataset remains protected and immutable)."
            ),
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": True,
            "requested_prompt": q,
        }

    # 2. Dropping columns or rows / destructive cleaning
    if _DROP_COL_RE.search(q) or _DROP_ROW_RE.search(q):
        if _DROP_COL_RE.search(q) and matched_cols:
            action_type = "drop_columns"
            desc = (
                f"Drop column(s) {matched_cols} on a new versioned copy of the dataset."
            )
        elif "null" in q.lower() or "missing" in q.lower():
            action_type = "drop_missing_rows"
            desc = "Drop rows containing missing values on a new versioned copy of the dataset."
        elif "duplicate" in q.lower():
            action_type = "drop_duplicates"
            desc = "Drop duplicate rows on a new versioned copy of the dataset."
        elif _DROP_COL_RE.search(q):
            action_type = "drop_columns"
            desc = "Drop specified column(s) on a new versioned copy of the dataset."
        else:
            action_type = "destructive_cleaning"
            desc = (
                "Perform data cleaning (drop empty columns, duplicates, and nulls) "
                "on a versioned copy."
            )

        return {
            "action_type": action_type,
            "risk_category": "drop_data",
            "risk_level": "high",
            "description": desc,
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": True,
            "requested_prompt": q,
        }

    # 3. Expensive ML model training
    if _ML_TRAIN_RE.search(q):
        return {
            "action_type": "train_ml_models",
            "risk_category": "ml_training",
            "risk_level": "medium",
            "description": (
                "Run multi-model ML training pipeline (Logistic/Linear, Random Forest, "
                "XGBoost, LightGBM) on the active dataset."
            ),
            "target_columns": matched_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": False,
            "requested_prompt": q,
        }

    # 4. Exporting potentially sensitive data
    if _EXPORT_RE.search(q):
        sensitive_cols = [
            c["name"]
            for c in schema_columns
            if c.get("name") and _SENSITIVE_COL_PATTERNS.search(str(c["name"]))
        ]
        return {
            "action_type": "export_sensitive_data",
            "risk_category": "export_sensitive_data",
            "risk_level": "high" if sensitive_cols else "medium",
            "description": (
                "Export dataset records"
                + (
                    f" (contains sensitive fields: {sensitive_cols})"
                    if sensitive_cols
                    else ""
                )
                + "."
            ),
            "target_columns": matched_cols or sensitive_cols,
            "sensitive_columns": sensitive_cols,
            "affected_rows_estimate": row_count,
            "creates_versioned_copy": False,
            "requested_prompt": q,
        }

    return None


def apply_versioned_cleaning(
    df: pd.DataFrame,
    proposed_action: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute a destructive cleaning / drop / transform action on `df.copy()`.
    Pandas 3.0 safe (no chained `inplace=True`).
    """
    work_df = df.copy()
    original_shape = list(work_df.shape)
    action_type = proposed_action.get("action_type", "destructive_cleaning")
    target_cols = proposed_action.get("target_columns") or []
    actions_log: list[dict[str, Any]] = []

    if action_type == "drop_columns":
        existing = [c for c in target_cols if c in work_df.columns]
        if existing:
            work_df = work_df.drop(columns=existing)
            actions_log.append({"action": "drop_columns", "columns": existing})
        else:
            # Drop completely empty columns if no specific column matched
            empty_cols = work_df.columns[work_df.isna().all()].tolist()
            if empty_cols:
                work_df = work_df.drop(columns=empty_cols)
                actions_log.append(
                    {"action": "drop_empty_columns", "columns": empty_cols}
                )

    elif action_type == "drop_missing_rows":
        subset = [c for c in target_cols if c in work_df.columns] or None
        before = len(work_df)
        work_df = work_df.dropna(subset=subset).reset_index(drop=True)
        removed = before - len(work_df)
        actions_log.append(
            {
                "action": "drop_missing_rows",
                "columns": subset,
                "rows_removed": removed,
            }
        )

    elif action_type == "drop_duplicates":
        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        removed = before - len(work_df)
        actions_log.append({"action": "drop_duplicates", "rows_removed": removed})

    else:
        # General destructive cleaning / overwrite-safe copy
        empty_cols = work_df.columns[work_df.isna().all()].tolist()
        if empty_cols:
            work_df = work_df.drop(columns=empty_cols)
            actions_log.append({"action": "drop_empty_columns", "columns": empty_cols})

        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        dup_removed = before - len(work_df)
        if dup_removed:
            actions_log.append(
                {"action": "drop_duplicates", "rows_removed": dup_removed}
            )

        for col in work_df.columns:
            if pd.api.types.is_numeric_dtype(work_df[col]):
                n_null = int(work_df[col].isna().sum())
                if n_null > 0:
                    med = work_df[col].median()
                    work_df[col] = work_df[col].fillna(med)
                    actions_log.append(
                        {
                            "action": "fill_numeric_null",
                            "column": col,
                            "filled": n_null,
                            "value": round(float(med), 4) if pd.notna(med) else None,
                        }
                    )
            else:
                n_null = int(work_df[col].isna().sum())
                if n_null > 0:
                    mode_vals = work_df[col].mode()
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    work_df[col] = work_df[col].fillna(fill_val)
                    actions_log.append(
                        {
                            "action": "fill_categorical_null",
                            "column": col,
                            "filled": n_null,
                            "value": str(fill_val),
                        }
                    )

    summary = {
        "original_shape": original_shape,
        "new_shape": list(work_df.shape),
        "rows_removed": original_shape[0] - work_df.shape[0],
        "cols_removed": original_shape[1] - work_df.shape[1],
        "actions": actions_log,
    }
    return work_df, summary
