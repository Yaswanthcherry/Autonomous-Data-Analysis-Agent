from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from core.database import get_db
from core.dependencies import get_current_user
from models.user import User
from models.dataset import Dataset
from models.analysis import AnalysisJob, AnalysisResult, Chart, MLModel
from tasks.pipeline import run_analysis_pipeline
import uuid

router = APIRouter()


@router.post("/{dataset_id}/start", status_code=202)
async def start_analysis(
    dataset_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Dataset).where(
            Dataset.id == dataset_id, Dataset.owner_id == current_user.id
        )
    )
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    job = AnalysisJob(
        id=str(uuid.uuid4()),
        dataset_id=dataset_id,
        status="pending",
        progress=0,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    # Trigger Celery task with graceful broker-unavailable handling
    try:
        run_analysis_pipeline.delay(
            job.id, dataset_id, dataset.file_path, dataset.file_type
        )
    except Exception as exc:
        logger.error(f"Celery dispatch failed for job {job.id}: {exc}")
        job.status = "failed"
        job.error_message = "Analysis task queue unavailable"
        await db.commit()
        raise HTTPException(
            status_code=503,
            detail="Analysis task queue is temporarily unavailable",
        )

    return {"job_id": job.id, "status": "pending"}


async def _get_authorized_job(
    job_id: str,
    db: AsyncSession,
    current_user: User,
) -> AnalysisJob:
    result = await db.execute(select(AnalysisJob).where(AnalysisJob.id == job_id))
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    ds_res = await db.execute(select(Dataset).where(Dataset.id == job.dataset_id))
    dataset = ds_res.scalar_one_or_none()
    if not dataset or dataset.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
    return job


@router.get("/{job_id}/status")
async def get_job_status(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    job = await _get_authorized_job(job_id, db, current_user)
    return {
        "job_id": job.id,
        "status": job.status,
        "current_stage": job.current_stage,
        "progress": job.progress,
        "error_message": job.error_message,
    }


@router.get("/{job_id}/results")
async def get_results(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await _get_authorized_job(job_id, db, current_user)
    result = await db.execute(
        select(AnalysisResult).where(AnalysisResult.job_id == job_id)
    )
    results = result.scalars().all()
    return [{"type": r.result_type, "data": r.data} for r in results]


@router.get("/{job_id}/charts")
async def get_charts(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await _get_authorized_job(job_id, db, current_user)
    result = await db.execute(select(Chart).where(Chart.job_id == job_id))
    charts = result.scalars().all()
    return [
        {
            "id": c.id,
            "title": c.title,
            "chart_type": c.chart_type,
            "plotly_json": c.plotly_json,
        }
        for c in charts
    ]


@router.get("/{job_id}/models")
async def get_models(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await _get_authorized_job(job_id, db, current_user)
    result = await db.execute(select(MLModel).where(MLModel.job_id == job_id))
    models_list = result.scalars().all()
    return [
        {
            "id": m.id,
            "model_name": m.model_name,
            "task_type": m.task_type,
            "metrics": m.metrics,
            "is_best": m.is_best,
            "feature_importance": m.feature_importance,
        }
        for m in models_list
    ]
