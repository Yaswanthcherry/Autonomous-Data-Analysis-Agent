"""
InsightAgent — AI-powered insights generation.

Responsibilities (Single Responsibility: insights only):
- Generate AI findings from analysis results
- Generate feature recommendations
- Generate business insights
- Generate executive summary

Uses OpenAI GPT-4o for natural language generation.
"""

from __future__ import annotations

from loguru import logger

from agents.schemas import InsightInput, InsightOutput
from services.ai_service import AIService


class InsightAgent:
    """
    Wraps AIService to produce typed InsightOutput.
    Maintains single responsibility while providing agent interface.
    """

    def generate(
        self,
        profile: dict,
        cleaning: dict,
        anomalies: dict,
        eda: dict,
        model_results: list,
        input_: InsightInput,
    ) -> InsightOutput:
        logger.info(f"[{input_.job_id[:8]}] InsightAgent generating AI insights")

        try:
            # Use existing service for core logic
            ai_service = AIService()

            # Generate all insights (async operations)
            import asyncio

            async def _generate_all():
                findings = await ai_service.explain_findings(
                    profile, cleaning, anomalies
                )
                feature_recs = await ai_service.recommend_features(eda, profile)
                business_insights = await ai_service.generate_business_insights(
                    eda, model_results
                )
                executive_summary = await ai_service.generate_executive_summary(
                    profile, eda, model_results, findings, business_insights
                )
                return findings, feature_recs, business_insights, executive_summary

            # Safe async execution in sync context
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures

                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        future = pool.submit(asyncio.run, _generate_all())
                        findings, feature_recs, business_insights, executive_summary = (
                            future.result()
                        )
                else:
                    findings, feature_recs, business_insights, executive_summary = (
                        loop.run_until_complete(_generate_all())
                    )
            except RuntimeError:
                findings, feature_recs, business_insights, executive_summary = (
                    asyncio.run(_generate_all())
                )

            output = InsightOutput(
                job_id=input_.job_id,
                findings=findings,
                feature_recommendations=feature_recs,
                business_insights=business_insights,
                executive_summary=executive_summary,
            )

            logger.info(
                f"[{input_.job_id[:8]}] Insights generated: {len(executive_summary)} chars summary"
            )
            return output
        except Exception as e:
            logger.error(f"[{input_.job_id[:8]}] InsightAgent failed: {e}")
            raise

    def synthesize_with_envelope(
        self,
        profile: dict,
        cleaning: dict,
        anomalies: dict,
        eda: dict,
        model_results: list,
        input_: InsightInput,
        *,
        dataset_id: str = "",
        dataset_version: int | str = 0,
        session_id: str | None = None,
        correlation_id: str | None = None,
        raw_llm_output: object | None = None,
        llm_repair_fn=None,
        conflicts: list | None = None,
        coordination_status: str = "complete",
        unavailable_analyses: list[str] | None = None,
        requires_human_approval: bool = False,
        max_retries: int = 2,
    ):
        """
        Generate insights (via AIService when configured, or grounded deterministic
        synthesis offline), validate into `StructuredAnalyticsResponse`, and emit
        a validated `AgentMessageEnvelope`.
        """
        from app.orchestration.contracts import build_agent_envelope
        from app.orchestration.structured_output import (
            parse_and_validate_analytics_output,
        )
        from core.config import settings

        try:
            used_llm = False
            fallback_reason: str | None = None
            raw_for_structured: object | None = raw_llm_output
            llm_out: InsightOutput | None = None

            if raw_for_structured is None and settings.GROQ_API_KEY:
                try:
                    llm_out = self.generate(
                        profile, cleaning, anomalies, eda, model_results, input_
                    )
                    used_llm = True
                    raw_for_structured = llm_out.findings
                except Exception as llm_exc:
                    logger.warning(
                        f"[{input_.job_id[:8]}] LLM insights unavailable ({llm_exc}); "
                        "falling back to grounded deterministic synthesis"
                    )
                    fallback_reason = str(llm_exc)

            safe_ds_id = dataset_id or input_.job_id or "dataset"
            structured_resp, validation_errors = parse_and_validate_analytics_output(
                raw_for_structured,
                dataset_id=safe_ds_id,
                dataset_version=dataset_version,
                profile_result=profile or None,
                eda_result=eda or None,
                anomaly_result=anomalies or None,
                conflicts=conflicts,
                coordination_status=coordination_status,
                unavailable_analyses=unavailable_analyses,
                requires_human_approval=requires_human_approval,
                llm_repair_fn=llm_repair_fn,
                max_retries=max_retries,
            )

            if llm_out is not None:
                payload = llm_out.model_dump()
                confidence = 0.85
            elif structured_resp.parse_mode in ("llm_structured", "repaired_json"):
                used_llm = True
                findings_text = (
                    "; ".join(structured_resp.key_findings) or structured_resp.summary
                )
                payload = {
                    "job_id": input_.job_id,
                    "findings": findings_text,
                    "feature_recommendations": (
                        "; ".join(structured_resp.risk_warnings)
                        or "Inspect skewed and high-cardinality features before modeling."
                    ),
                    "business_insights": findings_text,
                    "executive_summary": structured_resp.summary,
                }
                confidence = structured_resp.confidence
            else:
                rows = profile.get("rows") or (profile.get("shape") or {}).get("rows")
                cols = profile.get("cols") or (profile.get("shape") or {}).get("cols")
                known_task = eda.get("task_type") or (
                    input_.task_type
                    if input_.task_type not in ("", "exploratory")
                    else ""
                )
                known_target = eda.get("target_candidate") or (
                    input_.target_column
                    if input_.target_column not in ("", "N/A")
                    else ""
                )
                findings = (
                    f"Dataset has {rows} rows and {cols} columns"
                    + (f"; detected {known_task} structure" if known_task else "")
                    + (f" with target `{known_target}`." if known_target else ".")
                )
                claims: dict = {"rows": rows}
                if known_task:
                    claims["task_type"] = known_task
                if known_target:
                    claims["target_candidate"] = known_target
                payload = {
                    "job_id": input_.job_id,
                    "findings": findings,
                    "feature_recommendations": (
                        "Inspect skewed and high-cardinality features before modeling."
                    ),
                    "business_insights": findings,
                    "executive_summary": findings,
                    "claims": claims,
                }
                confidence = 0.7 if fallback_reason else 0.8

            payload["structured_output"] = structured_resp.model_dump()
            payload["output_validation_errors"] = validation_errors
            if raw_llm_output is not None:
                payload["raw_structured_text"] = raw_llm_output

            ver_int = 0
            if isinstance(dataset_version, int) and not isinstance(
                dataset_version, bool
            ):
                ver_int = dataset_version
            elif (
                isinstance(dataset_version, str)
                and dataset_version.lstrip("vV").isdigit()
            ):
                ver_int = int(dataset_version.lstrip("vV"))

            evidence = [
                {
                    "dataset_id": dataset_id,
                    "dataset_version": ver_int,
                    **({"session_id": session_id} if session_id else {}),
                    "source": (
                        "llm"
                        if used_llm
                        else (
                            "grounded_fallback"
                            if fallback_reason
                            else "grounded_synthesis"
                        )
                    ),
                    "parse_mode": structured_resp.parse_mode,
                    **(
                        {"llm_fallback_reason": fallback_reason}
                        if fallback_reason
                        else {}
                    ),
                    "metric_keys": [
                        "findings",
                        "executive_summary",
                        "structured_output",
                    ],
                }
            ]
            return build_agent_envelope(
                agent_name="InsightAgent",
                task_id=f"insights:{input_.job_id}",
                status="ok",
                result=payload,
                evidence=evidence,
                errors=[],
                confidence=confidence,
                correlation_id=correlation_id,
            )
        except Exception as exc:
            return build_agent_envelope(
                agent_name="InsightAgent",
                task_id=f"insights:{input_.job_id}",
                status="failed",
                result={},
                evidence=[
                    {
                        "dataset_id": dataset_id,
                        "dataset_version": int(dataset_version or 0),
                    }
                ],
                errors=[{"error_type": type(exc).__name__, "message": str(exc)}],
                confidence=0.0,
                correlation_id=correlation_id,
            )
