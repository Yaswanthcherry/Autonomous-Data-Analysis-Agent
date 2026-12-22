"""
CleanerAgent — data cleaning and preprocessing.

Responsibilities (Single Responsibility: cleaning only):
- Drop empty columns and duplicate rows
- Parse datetime columns
- Fill numeric nulls with median
- Fill categorical nulls with mode
- Track all cleaning actions

Returns cleaned DataFrame and detailed action log.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from agents.schemas import CleanerInput, CleanerOutput, CleaningAction
from services.data_cleaner import DataCleaner


class CleanerAgent:
    """
    Wraps DataCleaner service to produce typed CleanerOutput.
    Maintains single responsibility while providing agent interface.
    """

    def clean(
        self, df: pd.DataFrame, input_: CleanerInput
    ) -> tuple[pd.DataFrame, CleanerOutput]:
        logger.info(f"[{input_.job_id[:8]}] CleanerAgent running on shape {df.shape}")

        # Use existing service for core logic
        cleaner_service = DataCleaner()
        df_clean, report = cleaner_service.clean(df.copy())

        # Convert actions to typed format
        actions = []
        for action_dict in report["actions"]:
            action = CleaningAction(
                action=action_dict["action"],
                column=action_dict.get("column"),
                columns=action_dict.get("columns"),
                count=action_dict.get("count"),
                filled=action_dict.get("filled"),
                value=action_dict.get("value"),
            )
            actions.append(action)

        output = CleanerOutput(
            job_id=input_.job_id,
            original_shape=report["original_shape"],
            cleaned_shape=report["cleaned_shape"],
            actions=actions,
            rows_removed=report["original_shape"][0] - report["cleaned_shape"][0],
        )

        logger.info(f"[{input_.job_id[:8]}] Cleaning complete: {len(actions)} actions")
        return df_clean, output

    def run_with_envelope(
        self,
        df: pd.DataFrame,
        input_: CleanerInput,
        *,
        dataset_id: str = "",
        dataset_version: int = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Execute cleaning on a copy and return (df_clean, validated AgentMessageEnvelope)."""
        from app.orchestration.contracts import build_agent_envelope

        try:
            df_clean, out = self.clean(df.copy(), input_)
            payload = out.model_dump()
            evidence = [
                {
                    "dataset_id": dataset_id,
                    "dataset_version": int(dataset_version),
                    **({"session_id": session_id} if session_id else {}),
                    "row_count": int(out.original_shape[0]),
                    "cleaned_rows": int(out.cleaned_shape[0]),
                    "rows_removed": int(out.rows_removed),
                }
            ]
            env = build_agent_envelope(
                agent_name="CleanerAgent",
                task_id=f"clean:{input_.job_id}",
                status="ok",
                result=payload,
                evidence=evidence,
                errors=[],
                confidence=1.0,
                correlation_id=correlation_id,
            )
            return df_clean, env
        except Exception as exc:
            env = build_agent_envelope(
                agent_name="CleanerAgent",
                task_id=f"clean:{input_.job_id}",
                status="failed",
                result={},
                evidence=[
                    {"dataset_id": dataset_id, "dataset_version": int(dataset_version)}
                ],
                errors=[{"error_type": type(exc).__name__, "message": str(exc)}],
                confidence=0.0,
                correlation_id=correlation_id,
            )
            return df.copy(), env
