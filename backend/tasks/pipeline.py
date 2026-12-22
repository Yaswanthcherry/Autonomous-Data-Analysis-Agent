"""
Main analysis pipeline Celery task — orchestrates all 13 stages using agent-based architecture.

Phase 1 additions:
- Publishes progress events to Redis pub/sub channel (job:progress:<job_id>) so SSE
  can stream updates without DB polling.
- Parallelises Stage 5 (chart generation) and Stage 6 (initial AI insights): both
  depend only on the EDA output so they run concurrently via ThreadPoolExecutor.
- Caches dataset metadata in Redis via DatasetContextManager after profiling.
"""

import asyncio
import concurrent.futures
import uuid
from datetime import datetime, timezone
import pandas as pd
from loguru import logger

from tasks.celery_app import celery_app
from core.config import settings
from services.anomaly_detector import AnomalyDetector
from agents.planner_agent import PlannerAgent
from agents.profiler_agent import ProfilerAgent
from agents.cleaner_agent import CleanerAgent
from agents.eda_agent import EDAAgent
from agents.visualization_agent import VisualizationAgent
from agents.ml_agent import MLAgent
from agents.insight_agent import InsightAgent
from agents.report_agent import ReportAgent
from agents.schemas import (
    PlannerInput,
    ProfilerInput,
    CleanerInput,
    EDAInput,
    VisualizationInput,
    MLInput,
    InsightInput,
    ReportInput,
)


def _make_sync_session():
    """Create a synchronous SQLAlchemy session for Celery workers."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    # Handle different database backends
    if settings.DATABASE_URL.startswith("sqlite"):
        sync_url = settings.DATABASE_URL.replace("+aiosqlite", "")
        engine = create_engine(
            sync_url, pool_pre_ping=True, connect_args={"check_same_thread": False}
        )
    elif settings.DATABASE_URL.startswith("postgresql"):
        sync_url = settings.DATABASE_URL.replace("+asyncpg", "+psycopg2")
        engine = create_engine(sync_url, pool_pre_ping=True, pool_size=5)
    else:
        sync_url = settings.DATABASE_URL
        engine = create_engine(sync_url, pool_pre_ping=True, pool_size=5)

    Session = sessionmaker(bind=engine)
    return Session()


def _publish_progress(
    job_id: str, stage: str, progress: int, status: str = "running"
) -> None:
    """
    Publish a progress event to the Redis pub/sub channel for this job.
    Called from the Celery worker (sync context) — uses asyncio.run in a thread.
    Failures are non-fatal: SSE endpoint falls back to DB polling automatically.
    """
    if not settings.ENABLE_SSE_PUBSUB:
        return
    try:
        import json
        import redis as sync_redis  # sync client for Celery worker

        r = sync_redis.from_url(
            settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1
        )
        channel = f"job:progress:{job_id}"
        payload = json.dumps(
            {
                "job_id": job_id,
                "status": status,
                "current_stage": stage,
                "progress": progress,
            }
        )
        r.publish(channel, payload)
        r.close()
    except Exception as exc:
        logger.debug(f"[{job_id[:8]}] Redis pub/sub publish skipped: {exc}")


def _update_job(db, job_id: str, **kwargs):
    from models.analysis import AnalysisJob

    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if job:
            for k, v in kwargs.items():
                setattr(job, k, v)
            db.commit()
            db.refresh(job)
            # Publish progress to Redis pub/sub for SSE streaming
            stage = kwargs.get("current_stage") or (job.current_stage if job else "")
            progress = kwargs.get("progress") or (job.progress if job else 0)
            status = kwargs.get("status", "running")
            _publish_progress(job_id, stage or "", progress or 0, status)
    except Exception as e:
        logger.error(f"[{job_id[:8]}] Failed to update job: {e}")
        db.rollback()
        raise


def _save_result(db, job_id: str, result_type: str, data: dict):
    from models.analysis import AnalysisResult

    try:
        record = AnalysisResult(
            id=str(uuid.uuid4()),
            job_id=job_id,
            result_type=result_type,
            data=data,
        )
        db.add(record)
        db.commit()
    except Exception as e:
        logger.error(f"[{job_id[:8]}] Failed to save result {result_type}: {e}")
        db.rollback()
        raise


def _save_charts(db, job_id: str, charts: list):
    from models.analysis import Chart

    try:
        for c in charts:
            chart = Chart(
                id=str(uuid.uuid4()),
                job_id=job_id,
                title=c["title"],
                chart_type=c["chart_type"],
                plotly_json=c["plotly_json"],
            )
            db.add(chart)
        db.commit()
    except Exception as e:
        logger.error(f"[{job_id[:8]}] Failed to save charts: {e}")
        db.rollback()
        raise


def _save_models(db, job_id: str, model_results: list):
    from models.analysis import MLModel

    try:
        for m in model_results:
            ml = MLModel(
                id=str(uuid.uuid4()),
                job_id=job_id,
                model_name=m["model_name"],
                task_type=m["task_type"],
                metrics=m["metrics"],
                feature_importance=m.get("feature_importance", {}),
                is_best=m.get("is_best", False),
            )
            db.add(ml)
        db.commit()
    except Exception as e:
        logger.error(f"[{job_id[:8]}] Failed to save models: {e}")
        db.rollback()
        raise


def _save_report(db, job_id: str, pdf_path: str, summary: str, insights: str):
    from models.analysis import Report

    try:
        report = Report(
            id=str(uuid.uuid4()),
            job_id=job_id,
            pdf_path=pdf_path,
            executive_summary=summary,
            business_insights=insights,
        )
        db.add(report)
        db.commit()
    except Exception as e:
        logger.error(f"[{job_id[:8]}] Failed to save report: {e}")
        db.rollback()
        raise


def _run_async(coro):
    """Run an async coroutine from a sync context safely."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


@celery_app.task(bind=True, name="tasks.pipeline.run_analysis_pipeline", max_retries=0)
def run_analysis_pipeline(
    self, job_id: str, dataset_id: str, file_path: str, file_type: str
):
    db = _make_sync_session()
    ds = None
    try:
        logger.info(f"[{job_id[:8]}] Starting pipeline for dataset {dataset_id}")

        _update_job(
            db,
            job_id,
            status="running",
            started_at=datetime.now(timezone.utc),
            current_stage="loading",
            progress=5,
        )

        # ── Load Dataset ─────────────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: Loading {file_type} file: {file_path}")
        try:
            if file_type == "csv":
                df = pd.read_csv(file_path)
            elif file_type == "xlsx":
                df = pd.read_excel(file_path)
            elif file_type == "json":
                df = pd.read_json(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")

            # Validate dataset
            if df.empty:
                raise ValueError("Dataset is empty")
            if df.shape[0] < 10:
                logger.warning(
                    f"[{job_id[:8]}] Dataset has very few rows: {df.shape[0]}"
                )

            logger.info(f"[{job_id[:8]}] Loaded dataset shape: {df.shape}")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Failed to load dataset: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"Dataset loading failed: {str(e)}",
            )
            raise

        # ── Stage 0: Planning (Autonomous orchestration) ─────────────
        logger.info(f"[{job_id[:8]}] Stage: Planning")
        try:
            _update_job(db, job_id, current_stage="planning", progress=5)
            planner = PlannerAgent()
            planner_input = PlannerInput(
                file_path=file_path, file_type=file_type, job_id=job_id
            )
            plan = planner.plan(df, planner_input)
            _save_result(db, job_id, "planner", plan.model_dump())
            logger.info(
                f"[{job_id[:8]}] Plan: {plan.task_type}, "
                f"target={plan.target_column}, steps={len(plan.recommended_steps)}"
            )
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Planning stage failed: {e}")
            _update_job(
                db, job_id, status="failed", error_message=f"Planning failed: {str(e)}"
            )
            raise

        # ── Stage 1: Profile ─────────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: Profiling")
        try:
            _update_job(db, job_id, current_stage="profiling", progress=10)
            profiler = ProfilerAgent()
            profiler_input = ProfilerInput(job_id=job_id)
            profile_output = profiler.profile(df, profiler_input)
            profile = profile_output.model_dump()
            _save_result(db, job_id, "profile", profile)
            logger.info(
                f"[{job_id[:8]}] Profiling complete: {profile['rows']} rows, {profile['cols']} cols"
            )

            # Update dataset row/col counts
            from models.dataset import Dataset

            ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
            if ds:
                ds.row_count = profile["rows"]
                ds.col_count = profile["cols"]
                ds.status = "analyzing"
                db.commit()

            # ── Phase 1: Cache dataset metadata for fast queries ──────
            if settings.ENABLE_REDIS_CACHE:
                try:
                    from services.dataset_context_manager import DatasetContextManager

                    _run_async(
                        DatasetContextManager().get_or_build(dataset_id, df, file_path)
                    )
                    logger.debug(f"[{job_id[:8]}] Dataset metadata cached in Redis")
                except Exception as cache_err:
                    logger.debug(
                        f"[{job_id[:8]}] Metadata caching skipped: {cache_err}"
                    )
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Profiling stage failed: {e}")
            _update_job(
                db, job_id, status="failed", error_message=f"Profiling failed: {str(e)}"
            )
            raise

        # ── Stage 2: Clean ───────────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: Cleaning")
        try:
            _update_job(db, job_id, current_stage="cleaning", progress=18)
            cleaner = CleanerAgent()
            cleaner_input = CleanerInput(
                job_id=job_id, original_shape=[profile["rows"], profile["cols"]]
            )
            df_clean, cleaner_output = cleaner.clean(df.copy(), cleaner_input)
            cleaning_report = cleaner_output.model_dump()
            _save_result(db, job_id, "cleaning", cleaning_report)
            logger.info(
                f"[{job_id[:8]}] Cleaning complete: {len(cleaning_report['actions'])} actions"
            )
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Cleaning stage failed: {e}")
            _update_job(
                db, job_id, status="failed", error_message=f"Cleaning failed: {str(e)}"
            )
            raise

        # ── Stage 3: Anomaly Detection ───────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: Anomaly Detection")
        try:
            _update_job(db, job_id, current_stage="anomaly_detection", progress=26)
            anomalies = AnomalyDetector().detect(df_clean)
            _save_result(db, job_id, "anomalies", anomalies)
            logger.info(f"[{job_id[:8]}] Anomaly detection complete")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Anomaly detection stage failed: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"Anomaly detection failed: {str(e)}",
            )
            raise

        # ── Stage 4: EDA ─────────────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: EDA")
        try:
            _update_job(db, job_id, current_stage="eda", progress=34)
            eda_agent = EDAAgent()
            eda_input = EDAInput(job_id=job_id, target_column=plan.target_column)
            eda_output = eda_agent.analyze(df_clean, eda_input)
            eda = eda_output.model_dump()
            # Override with planner's task type and target for consistency
            eda["task_type"] = plan.task_type
            eda["target_candidate"] = plan.target_column
            _save_result(db, job_id, "eda", eda)
            logger.info(f"[{job_id[:8]}] EDA complete: task_type={eda['task_type']}")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] EDA stage failed: {e}")
            _update_job(
                db, job_id, status="failed", error_message=f"EDA failed: {str(e)}"
            )
            raise

        # ── Stage 5 & 6 (Parallel): Charts + Initial AI Insights ─────
        # Both depend only on df_clean and eda — safe to run concurrently.
        # Falls back to sequential execution if parallelism is disabled.
        logger.info(
            f"[{job_id[:8]}] Stage: Charts + Initial AI Insights "
            f"(parallel={settings.ENABLE_PARALLEL_PIPELINE})"
        )
        try:
            _update_job(db, job_id, current_stage="chart_generation", progress=44)

            def _run_charts():
                viz_agent = VisualizationAgent()
                viz_input = VisualizationInput(
                    job_id=job_id,
                    task_type=plan.task_type,
                    target_column=plan.target_column or "",
                )
                viz_output = viz_agent.generate(df_clean, eda, viz_input)
                return [c.model_dump() for c in viz_output.charts]

            def _run_initial_insights():
                _insight_agent = InsightAgent()
                _insight_input = InsightInput(
                    job_id=job_id,
                    task_type=plan.task_type,
                    target_column=plan.target_column or "",
                )
                out = _insight_agent.generate(
                    profile, cleaning_report, anomalies, eda, [], _insight_input
                )
                return out.model_dump()

            if settings.ENABLE_PARALLEL_PIPELINE:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    future_charts = executor.submit(_run_charts)
                    future_insights = executor.submit(_run_initial_insights)
                    charts = future_charts.result()
                    insights_dict = future_insights.result()
            else:
                charts = _run_charts()
                insights_dict = _run_initial_insights()

            _save_charts(db, job_id, charts)
            logger.info(
                f"[{job_id[:8]}] Chart generation complete: {len(charts)} charts"
            )

            _update_job(db, job_id, current_stage="ai_insights", progress=54)
            insight_agent = InsightAgent()  # keep reference for stage 10 reuse
            _save_result(db, job_id, "findings", {"text": insights_dict["findings"]})
            _save_result(
                db,
                job_id,
                "feature_recommendations",
                {"text": insights_dict["feature_recommendations"]},
            )
            logger.info(f"[{job_id[:8]}] Initial insights complete")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Charts/Initial insights stage failed: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"Charts/Initial insights failed: {str(e)}",
            )
            raise

        # ── Stage 8 & 9: Model Training & Comparison ─────────────────
        logger.info(f"[{job_id[:8]}] Stage: Model Training")
        model_results = []
        try:
            _update_job(db, job_id, current_stage="model_training", progress=70)
            if (
                plan.target_column
                and plan.target_column in df_clean.columns
                and plan.task_type in ("classification", "regression")
            ):
                ml_agent = MLAgent()
                ml_input = MLInput(
                    job_id=job_id,
                    task_type=plan.task_type,
                    target_column=plan.target_column,
                )
                ml_output = ml_agent.train(df_clean, ml_input)
                model_results = [m.model_dump() for m in ml_output.models]
                _save_models(db, job_id, model_results)
                logger.info(
                    f"[{job_id[:8]}] Model training complete: {len(model_results)} models"
                )
            else:
                logger.info(
                    f"[{job_id[:8]}] Skipping model training "
                    "(no valid target or unsupported task type)"
                )
            _update_job(db, job_id, current_stage="model_comparison", progress=78)
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Model training stage failed: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"Model training failed: {str(e)}",
            )
            raise

        # ── Stage 10-11: Final Insights with model results ────────────
        logger.info(f"[{job_id[:8]}] Stage: Final Insights")
        try:
            _update_job(db, job_id, current_stage="business_insights", progress=84)
            insight_input_with_models = InsightInput(
                job_id=job_id,
                task_type=plan.task_type,
                target_column=plan.target_column or "",
            )
            insight_output_final = insight_agent.generate(
                profile,
                cleaning_report,
                anomalies,
                eda,
                model_results,
                insight_input_with_models,
            )
            insights_dict_final = insight_output_final.model_dump()
            _save_result(
                db,
                job_id,
                "business_insights",
                {"text": insights_dict_final["business_insights"]},
            )
            _save_result(
                db,
                job_id,
                "executive_summary",
                {"text": insights_dict_final["executive_summary"]},
            )
            logger.info(f"[{job_id[:8]}] Final insights complete")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Final insights stage failed: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"Final insights failed: {str(e)}",
            )
            raise

        # ── Stage 12: PDF Export ──────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: PDF Export")
        try:
            _update_job(db, job_id, current_stage="pdf_export", progress=96)
            report_agent = ReportAgent()
            report_input = ReportInput(job_id=job_id, output_dir=settings.UPLOAD_DIR)
            report_output = report_agent.generate(
                profile=profile,
                cleaning=cleaning_report,
                eda=eda,
                model_results=model_results,
                findings=insights_dict_final["findings"],
                feature_recs=insights_dict_final["feature_recommendations"],
                insights=insights_dict_final["business_insights"],
                summary=insights_dict_final["executive_summary"],
                input_=report_input,
            )
            _save_report(
                db,
                job_id,
                report_output.pdf_path,
                insights_dict_final["executive_summary"],
                insights_dict_final["business_insights"],
            )
            logger.info(f"[{job_id[:8]}] PDF export complete: {report_output.pdf_path}")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] PDF export stage failed: {e}")
            _update_job(
                db,
                job_id,
                status="failed",
                error_message=f"PDF export failed: {str(e)}",
            )
            raise

        # ── Complete ──────────────────────────────────────────────────
        logger.info(f"[{job_id[:8]}] Stage: Completion")
        try:
            _update_job(
                db,
                job_id,
                status="completed",
                current_stage="complete",
                progress=100,
                completed_at=datetime.now(timezone.utc),
            )

            # Update dataset status
            if ds:
                ds.status = "analyzed"
                db.commit()

            logger.info(f"[{job_id[:8]}] Pipeline completed successfully ✓")
            return {"status": "completed", "job_id": job_id}
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Completion stage failed: {e}")
            raise

    except Exception as exc:
        logger.exception(f"[{job_id[:8]}] Pipeline failed with exception")
        try:
            _update_job(db, job_id, status="failed", error_message=str(exc)[:500])
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Failed to update job status to failed: {e}")
        raise exc
    finally:
        try:
            db.close()
            logger.info(f"[{job_id[:8]}] Database session closed")
        except Exception as e:
            logger.error(f"[{job_id[:8]}] Error closing database session: {e}")
