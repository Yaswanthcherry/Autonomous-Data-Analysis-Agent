"""
ReportAgent — PDF report generation.

Responsibilities (Single Responsibility: reporting only):
- Compile all analysis results into a structured PDF
- Include charts, tables, and insights
- Generate executive summary
- Save PDF to output directory

Uses ReportLab for PDF generation.
"""

from __future__ import annotations

from typing import Any, Optional, Union

from loguru import logger

from agents.schemas import ReportInput, ReportOutput, StructuredAnalyticsResponse
from app.orchestration.structured_output import (
    build_deterministic_analytics_fallback,
    parse_and_validate_analytics_output,
)
from services.pdf_service import PDFService


class ReportAgent:
    """
    Wraps PDFService to produce typed ReportOutput.
    Maintains single responsibility while providing agent interface.
    """

    def generate(
        self,
        profile: dict,
        cleaning: dict,
        eda: dict,
        model_results: list,
        findings: str,
        feature_recs: str,
        insights: str,
        summary: str,
        input_: ReportInput,
    ) -> ReportOutput:
        logger.info(f"[{input_.job_id[:8]}] ReportAgent generating PDF")

        # Use existing service for core logic
        pdf_service = PDFService()
        pdf_path = pdf_service.generate(
            job_id=input_.job_id,
            profile=profile,
            cleaning=cleaning,
            eda=eda,
            model_results=model_results,
            findings=findings,
            feature_recs=feature_recs,
            insights=insights,
            summary=summary,
            output_dir=input_.output_dir,
        )

        output = ReportOutput(
            job_id=input_.job_id,
            pdf_path=pdf_path,
            page_count=1,  # PDFService doesn't return page count, default to 1
        )

        logger.info(f"[{input_.job_id[:8]}] PDF generated: {pdf_path}")
        return output

    def build_structured_report(
        self,
        *,
        dataset_id: str,
        dataset_version: Union[int, str, None] = None,
        profile: Optional[dict[str, Any]] = None,
        eda: Optional[dict[str, Any]] = None,
        anomalies: Optional[dict[str, Any]] = None,
        conflicts: Optional[list[dict[str, Any]]] = None,
        coordination_status: str = "complete",
        unavailable_analyses: Optional[list[str]] = None,
        requires_human_approval: bool = False,
        raw_llm_output: Any = None,
        llm_repair_fn: Any = None,
        max_retries: int = 2,
    ) -> tuple[StructuredAnalyticsResponse, list[dict[str, Any]]]:
        """
        Produce a validated `StructuredAnalyticsResponse` summary alongside PDF
        reporting without mutating existing `ReportOutput` behavior.
        """
        if raw_llm_output is not None or llm_repair_fn is not None:
            return parse_and_validate_analytics_output(
                raw_llm_output,
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                profile_result=profile,
                eda_result=eda,
                anomaly_result=anomalies,
                conflicts=conflicts,
                coordination_status=coordination_status,
                unavailable_analyses=unavailable_analyses,
                requires_human_approval=requires_human_approval,
                llm_repair_fn=llm_repair_fn,
                max_retries=max_retries,
            )

        resp = build_deterministic_analytics_fallback(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            profile_result=profile,
            eda_result=eda,
            anomaly_result=anomalies,
            conflicts=conflicts,
            coordination_status=coordination_status,
            unavailable_analyses=unavailable_analyses,
            requires_human_approval=requires_human_approval,
        )
        return resp, []

    def run_with_envelope(
        self,
        profile: dict,
        cleaning: dict,
        eda: dict,
        model_results: list,
        findings: str,
        feature_recs: str,
        insights: str,
        summary: str,
        input_: ReportInput,
        *,
        dataset_id: str = "",
        dataset_version: int = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Validate inputs, build PDF report, and return an `AgentMessageEnvelope`."""
        from app.orchestration.contracts import build_agent_envelope
        from app.orchestration.retry_policy import classify_error_category

        try:
            if not isinstance(input_.output_dir, str) or not input_.output_dir.strip():
                raise ValueError("ReportInput.output_dir must be a non-empty directory")

            out = self.generate(
                profile=profile or {},
                cleaning=cleaning or {},
                eda=eda or {},
                model_results=model_results or [],
                findings=findings or "",
                feature_recs=feature_recs or "",
                insights=insights or "",
                summary=summary or "",
                input_=input_,
            )
            return build_agent_envelope(
                agent_name="ReportAgent",
                task_id=f"report:{input_.job_id}",
                status="ok",
                result=out.model_dump(),
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": int(dataset_version),
                        **({"session_id": session_id} if session_id else {}),
                        "pdf_path": out.pdf_path,
                        "page_count": out.page_count,
                    }
                ],
                errors=[],
                confidence=1.0,
                correlation_id=correlation_id,
            )
        except Exception as exc:
            cat = classify_error_category(exc)
            return build_agent_envelope(
                agent_name="ReportAgent",
                task_id=f"report:{input_.job_id}",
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
