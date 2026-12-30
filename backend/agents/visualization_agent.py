"""
VisualizationAgent — chart and visualization generation.

Responsibilities (Single Responsibility: visualization only):
- Generate histograms for numeric columns
- Generate boxplots for numeric columns
- Generate heatmaps for correlations
- Generate scatter matrices
- Generate bar charts for categorical columns

Returns Plotly JSON for each chart.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from agents.schemas import VisualizationInput, VisualizationOutput, ChartSpec
from services.chart_service import ChartService


class VisualizationAgent:
    """
    Wraps ChartService to produce typed VisualizationOutput.
    Maintains single responsibility while providing agent interface.
    """

    def generate(
        self, df: pd.DataFrame, eda: dict, input_: VisualizationInput
    ) -> VisualizationOutput:
        logger.info(f"[{input_.job_id[:8]}] VisualizationAgent generating charts")

        # Use existing service for core logic
        chart_service = ChartService()
        charts_dict = chart_service.generate_all(df, eda)

        # Convert to typed format
        charts = []
        for chart_dict in charts_dict:
            chart = ChartSpec(
                title=chart_dict["title"],
                chart_type=chart_dict["chart_type"],
                plotly_json=chart_dict["plotly_json"],
            )
            charts.append(chart)

        output = VisualizationOutput(
            job_id=input_.job_id,
            charts=charts,
            chart_count=len(charts),
        )

        logger.info(f"[{input_.job_id[:8]}] Generated {len(charts)} charts")
        return output

    def run_with_envelope(
        self,
        df: pd.DataFrame,
        eda: dict,
        input_: VisualizationInput,
        *,
        dataset_id: str = "",
        dataset_version: int = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Validate arguments, generate charts, and return a validated `AgentMessageEnvelope`."""
        from app.orchestration.contracts import build_agent_envelope
        from app.orchestration.retry_policy import classify_error_category

        try:
            if not isinstance(df, pd.DataFrame) or df.empty:
                raise ValueError(
                    "VisualizationAgent requires a non-empty pandas DataFrame"
                )
            if not isinstance(eda, dict):
                raise ValueError("VisualizationAgent requires eda dict metadata")

            out = self.generate(df, eda, input_)
            payload = out.model_dump()
            evidence = [
                {
                    "dataset_id": dataset_id,
                    "dataset_version": int(dataset_version),
                    **({"session_id": session_id} if session_id else {}),
                    "chart_count": out.chart_count,
                    "chart_types": [c.chart_type for c in out.charts],
                }
            ]
            return build_agent_envelope(
                agent_name="VisualizationAgent",
                task_id=f"visualization:{input_.job_id}",
                status="ok",
                result=payload,
                evidence=evidence,
                errors=[],
                confidence=1.0 if out.chart_count > 0 else 0.7,
                correlation_id=correlation_id,
            )
        except Exception as exc:
            cat = classify_error_category(exc)
            return build_agent_envelope(
                agent_name="VisualizationAgent",
                task_id=f"visualization:{input_.job_id}",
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
