"""
EDAAgent — exploratory data analysis.

Responsibilities (Single Responsibility: EDA only):
- Compute correlation matrix
- Detect skewed columns
- Detect high cardinality columns
- Analyze class balance
- Identify target candidate and task type

Does NOT modify data. Does NOT call external APIs.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from agents.schemas import EDAInput, EDAOutput
from services.eda_service import EDAService


class EDAAgent:
    """
    Wraps EDAService to produce typed EDAOutput.
    Maintains single responsibility while providing agent interface.
    """

    def analyze(self, df: pd.DataFrame, input_: EDAInput) -> EDAOutput:
        logger.info(f"[{input_.job_id[:8]}] EDAAgent running on shape {df.shape}")

        # Use existing service for core logic
        eda_service = EDAService()
        eda_dict = eda_service.analyze(df)

        # Convert to typed output
        output = EDAOutput(
            job_id=input_.job_id,
            task_type=eda_dict["task_type"],
            target_candidate=eda_dict["target_candidate"],
            correlation_matrix=eda_dict["correlation_matrix"],
            skewed_columns=eda_dict["skewed_columns"],
            high_cardinality_columns=eda_dict["high_cardinality_columns"],
            class_balance={str(k): v for k, v in eda_dict["class_balance"].items()},
        )

        logger.info(
            f"[{input_.job_id[:8]}] EDA complete: "
            f"task={output.task_type}, target={output.target_candidate}"
        )
        return output

    def run_with_envelope(
        self,
        df: pd.DataFrame,
        input_: EDAInput,
        *,
        dataset_id: str = "",
        dataset_version: int = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Execute EDA and return a validated `AgentMessageEnvelope`."""
        from app.orchestration.contracts import build_agent_envelope

        try:
            out = self.analyze(df, input_)
            payload = out.model_dump()
            evidence = [
                {
                    "dataset_id": dataset_id,
                    "dataset_version": int(dataset_version),
                    **({"session_id": session_id} if session_id else {}),
                    "row_count": int(len(df)),
                    "task_type": out.task_type,
                    "target_candidate": out.target_candidate,
                    "metric_keys": list(payload.keys()),
                }
            ]
            return build_agent_envelope(
                agent_name="EDAAgent",
                task_id=f"eda:{input_.job_id}",
                status="ok",
                result=payload,
                evidence=evidence,
                errors=[],
                confidence=1.0,
                correlation_id=correlation_id,
            )
        except Exception as exc:
            return build_agent_envelope(
                agent_name="EDAAgent",
                task_id=f"eda:{input_.job_id}",
                status="failed",
                result={},
                evidence=[
                    {"dataset_id": dataset_id, "dataset_version": int(dataset_version)}
                ],
                errors=[{"error_type": type(exc).__name__, "message": str(exc)}],
                confidence=0.0,
                correlation_id=correlation_id,
            )
