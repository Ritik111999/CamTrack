"""Video upload and offline analysis routes (isolated from live analytics)."""

import os
import uuid
from datetime import datetime, timezone
from typing import List, Optional

import cv2
from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.auth import get_current_user, require_role
from app.config import settings
from app.core.database import get_session
from app.core.security import decode_access_token
from app.models.database import VideoAnalysisJob
from app.services.video_analysis_service import video_analysis_service

router = APIRouter(prefix="/videos", tags=["video-analysis"])

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _ensure_dirs():
    os.makedirs(settings.uploads_dir, exist_ok=True)
    os.makedirs(settings.exports_dir, exist_ok=True)


def _serialize_job(job: VideoAnalysisJob) -> dict:
    live = video_analysis_service.get_state(job.id)
    if live:
        return {
            "id": job.id,
            "filename": job.filename,
            "original_filename": job.original_filename,
            "status": live.status,
            "progress": live.progress,
            "total_frames": live.total_frames or job.total_frames or 0,
            "processed_frames": live.processed_frames,
            "entries": live.entries,
            "exits": live.exits,
            "unique_track_sessions": live.unique_track_sessions,
            "peak_visible": live.peak_visible,
            "avg_dwell_seconds": live.avg_dwell_seconds,
            "has_output_video": bool(live.output_video_path and os.path.exists(live.output_video_path)),
            "has_csv": bool(live.output_csv_path and os.path.exists(live.output_csv_path)),
            "events": live.events[-100:],
            "error_message": live.error_message,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        }
    out_video = os.path.join(settings.exports_dir, f"{job.id}_annotated.mp4")
    out_csv = os.path.join(settings.exports_dir, f"{job.id}_report.csv")
    return {
        "id": job.id,
        "filename": job.filename,
        "original_filename": job.original_filename,
        "status": job.status,
        "progress": job.progress,
        "total_frames": job.total_frames or 0,
        "processed_frames": job.processed_frames,
        "entries": job.entries,
        "exits": job.exits,
        "has_output_video": os.path.exists(out_video),
        "has_csv": os.path.exists(out_csv),
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    _ensure_dirs()
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    safe_name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(settings.uploads_dir, safe_name)

    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    with open(path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                f.close()
                os.remove(path)
                raise HTTPException(status_code=400, detail=f"File exceeds {settings.max_upload_mb} MB limit")
            f.write(chunk)

    cap = cv2.VideoCapture(path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) if cap.isOpened() else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if cap.isOpened() else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if cap.isOpened() else 0
    cap.release()

    if width == 0 or height == 0:
        os.remove(path)
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable video")

    job = VideoAnalysisJob(
        filename=safe_name,
        original_filename=os.path.basename(file.filename or safe_name),
        file_path=path,
        status="queued",
        total_frames=total_frames,
        created_by_user_id=user.id,
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)
    data = _serialize_job(job)
    data["width"] = width
    data["height"] = height
    data["fps"] = round(fps, 2)
    data["duration_seconds"] = round(total_frames / max(fps, 1.0), 1)
    return data


@router.get("/jobs")
async def list_jobs(
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    result = await session.execute(select(VideoAnalysisJob).order_by(VideoAnalysisJob.created_at.desc()))
    jobs = result.scalars().all()
    out = []
    dirty = False
    for job in jobs:
        live = video_analysis_service.get_state(job.id)
        if live and live.status in {"completed", "failed", "cancelled"} and job.status != live.status:
            job.status = live.status
            job.progress = live.progress
            job.processed_frames = live.processed_frames
            job.entries = live.entries
            job.exits = live.exits
            job.error_message = live.error_message
            job.completed_at = datetime.now(timezone.utc)
            dirty = True
        out.append(_serialize_job(job))
    if dirty:
        await session.commit()
    return out


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    job = await session.get(VideoAnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    live = video_analysis_service.get_state(job.id)
    if live and live.status in {"completed", "failed", "cancelled"} and job.status != live.status:
        job.status = live.status
        job.progress = live.progress
        job.processed_frames = live.processed_frames
        job.entries = live.entries
        job.exits = live.exits
        job.error_message = live.error_message
        job.completed_at = datetime.now(timezone.utc)
        await session.commit()
    return _serialize_job(job)


@router.get("/jobs/{job_id}/preview")
async def preview_frame(
    job_id: str,
    token: Optional[str] = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    if not token or decode_access_token(token) is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    job = await session.get(VideoAnalysisJob, job_id)
    if not job or not os.path.exists(job.file_path):
        raise HTTPException(status_code=404, detail="Video not found")
    cap = cv2.VideoCapture(job.file_path)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise HTTPException(status_code=500, detail="Could not read preview frame")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Encoding failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.post("/jobs/{job_id}/start")
async def start_job(
    job_id: str,
    payload: dict = Body(default={}),
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    job = await session.get(VideoAnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not os.path.exists(job.file_path):
        raise HTTPException(status_code=404, detail="Uploaded video file missing")

    lines = payload.get("lines") or []
    zones = payload.get("zones") or []
    conf = float(payload.get("confidence", settings.confidence_threshold))
    model_name = payload.get("model_name") or settings.model_name

    job.status = "running"
    job.progress = 0.0
    job.error_message = None
    await session.commit()

    video_analysis_service.start_job(
        job_id=job.id,
        file_path=job.file_path,
        lines=lines,
        zones=zones,
        conf=conf,
        model_name=model_name,
    )
    return _serialize_job(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    job = await session.get(VideoAnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    video_analysis_service.cancel(job_id)
    job.status = "cancelled"
    await session.commit()
    return {"ok": True}


@router.get("/jobs/{job_id}/output")
async def download_output_video(
    job_id: str,
    token: Optional[str] = Query(default=None),
    session: AsyncSession = Depends(get_session),
):
    if not token or decode_access_token(token) is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    out_path = os.path.join(settings.exports_dir, f"{job_id}_annotated.mp4")
    if not os.path.exists(out_path):
        raise HTTPException(status_code=404, detail="Annotated video not available yet")
    return FileResponse(out_path, media_type="video/mp4", filename=f"{job_id}_annotated.mp4")


@router.get("/jobs/{job_id}/csv")
async def download_job_csv(
    job_id: str,
    user=Depends(get_current_user),
):
    out_csv = os.path.join(settings.exports_dir, f"{job_id}_report.csv")
    if not os.path.exists(out_csv):
        raise HTTPException(status_code=404, detail="CSV report not available yet")
    return FileResponse(out_csv, media_type="text/csv", filename=f"video_analysis_{job_id[:8]}.csv")


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_job(
    job_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    job = await session.get(VideoAnalysisJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    video_analysis_service.cancel(job_id)
    for p in (
        job.file_path,
        os.path.join(settings.exports_dir, f"{job_id}_annotated.mp4"),
        os.path.join(settings.exports_dir, f"{job_id}_report.csv"),
    ):
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
    await session.delete(job)
    await session.commit()
    return None
