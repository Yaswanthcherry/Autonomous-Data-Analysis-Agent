"""
MLAgent — machine learning model training and comparison.

Responsibilities (Single Responsibility: ML only):
- Train multiple models (LR, RF, XGBoost, LightGBM)
- Evaluate models with appropriate metrics
- Compare model performance
- Select best model

Does NOT modify data. Uses scikit-learn, XGBoost, LightGBM.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from agents.schemas import MLInput, MLOutput, ModelResult
from services.ml_service import MLService


class MLAgent:
    """
    Wraps MLService to produce typed MLOutput.
    Maintains single responsibility while providing agent interface.
    """

    def train(self, df: pd.DataFrame, input_: MLInput) -> MLOutput:
        logger.info(f"[{input_.job_id[:8]}] MLAgent training {input_.task_type} models")

        # Use existing service for core logic
        ml_service = MLService()
        model_results_dict = ml_service.train(
            df, input_.task_type, input_.target_column
        )

        # Convert to typed format
        models = []
        best_model = None
        for model_dict in model_results_dict:
            model = ModelResult(
                model_name=model_dict["model_name"],
                task_type=model_dict["task_type"],
                metrics=model_dict["metrics"],
                feature_importance=model_dict.get("feature_importance", {}),
                is_best=model_dict.get("is_best", False),
            )
            models.append(model)
            if model.is_best:
                best_model = model

        output = MLOutput(
            job_id=input_.job_id,
            task_type=input_.task_type,
            target_column=input_.target_column,
            models=models,
            best_model=best_model,
        )

        best_name = best_model.model_name if best_model else "None"
        logger.info(
            f"[{input_.job_id[:8]}] Trained {len(models)} models, best: {best_name}"
        )
        return output

    def run_with_envelope(
        self,
        df: pd.DataFrame,
        input_: MLInput,
        *,
        dataset_id: str = "",
        dataset_version: int = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Validate arguments, train ML models, and return a validated `AgentMessageEnvelope`."""
        from app.orchestration.contracts import build_agent_envelope
        from app.orchestration.retry_policy import classify_error_category

        try:
            if not isinstance(df, pd.DataFrame) or df.empty:
                raise ValueError("MLAgent requires a non-empty pandas DataFrame")
            if not input_.target_column or input_.target_column not in df.columns:
                raise ValueError(
                    f"Target column '{input_.target_column}' not found in dataset"
                )
            if input_.task_type not in ("classification", "regression"):
                raise ValueError(
                    f"Unsupported ML task_type '{input_.task_type}' for supervised training"
                )

            out = self.train(df, input_)
            payload = out.model_dump()
            evidence = [
                {
                    "dataset_id": dataset_id,
                    "dataset_version": int(dataset_version),
                    **({"session_id": session_id} if session_id else {}),
                    "task_type": out.task_type,
                    "target_column": out.target_column,
                    "models_trained": [m.model_name for m in out.models],
                    "best_model": out.best_model.model_name if out.best_model else None,
                }
            ]
            return build_agent_envelope(
                agent_name="MLAgent",
                task_id=f"ml:{input_.job_id}",
                status="ok" if out.models else "failed",
                result=payload,
                evidence=evidence,
                errors=(
                    []
                    if out.models
                    else [
                        {
                            "error_type": "NoModelsTrained",
                            "message": "No models succeeded",
                        }
                    ]
                ),
                error_category=None if out.models else "execution_error",
                confidence=1.0 if out.models else 0.0,
                correlation_id=correlation_id,
            )
        except Exception as exc:
            cat = classify_error_category(exc)
            return build_agent_envelope(
                agent_name="MLAgent",
                task_id=f"ml:{input_.job_id}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": int(dataset_version),
                        **({"session_id": session_id} if session_id else {}),
                    }
                ],
                errors=[{"error_type": type(exc).__name__, "message": str(exc)}],
                error_category=cat,
                confidence=0.0,
                correlation_id=correlation_id,
            )
