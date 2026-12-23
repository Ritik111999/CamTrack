"""Reports routes with real DB queries and formula-injection-safe CSV exports."""

import csv
import io
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.models.database import Alert, Camera, CameraHealthEvent, CrossingEvent, ZoneVisit

router = APIRouter(prefix="/reports", tags=["reports"])


def _escape_formula(value: object) -> str:
    """Protect CSV exports against spreadsheet formula injection."""
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _since(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


@router.get("/summary")
async def report_summary(
    days: int = Query(default=1, ge=1, le=90),
    session: AsyncSession = Depends(get_session),
    cm=Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    since = _since(days)
    workers = cm.list_workers()
    visible = sum(
        sum(1 for t in w.get_tracks() if t.get("status") == "active")
        for w in workers.values()
    )
    entries = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "entry", CrossingEvent.timestamp >= since))).scalar() or 0)
    exits = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "exit", CrossingEvent.timestamp >= since))).scalar() or 0)
    zone_visits = int((await session.execute(select(func.count(ZoneVisit.id)).where(ZoneVisit.entered_at >= since))).scalar() or 0)
    avg_dwell = float((await session.execute(select(func.avg(ZoneVisit.duration_seconds)).where(ZoneVisit.duration_seconds.is_not(None), ZoneVisit.entered_at >= since))).scalar() or 0.0)
    alerts_count = int((await session.execute(select(func.count(Alert.id)).where(Alert.triggered_at >= since))).scalar() or 0)
    cameras_count = int((await session.execute(select(func.count(Camera.id)))).scalar() or 0)
    return {
        "period_days": days,
        "cameras_total": cameras_count,
        "cameras_running": len(workers),
        "visible_people_now": visible,
        "total_entries": entries,
        "total_exits": exits,
        "zone_visits": zone_visits,
        "average_dwell_seconds": round(avg_dwell, 1),
        "alerts_triggered": alerts_count,
    }


@router.get("/crossings")
async def report_crossings(
    days: int = Query(default=7, ge=1, le=90),
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    q = select(CrossingEvent).where(CrossingEvent.timestamp >= _since(days)).order_by(CrossingEvent.timestamp.desc()).limit(500)
    if camera_id:
        q = q.where(CrossingEvent.camera_id == camera_id)
    rows = (await session.execute(q)).scalars().all()
    return [
        {
            "id": r.id,
            "camera_id": r.camera_id,
            "session_id": r.session_id,
            "line_id": r.line_id,
            "track_id": r.track_id,
            "direction": r.direction,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
        }
        for r in rows
    ]


@router.get("/zones")
async def report_zones(
    days: int = Query(default=7, ge=1, le=90),
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    q = select(ZoneVisit).where(ZoneVisit.entered_at >= _since(days)).order_by(ZoneVisit.entered_at.desc()).limit(500)
    if camera_id:
        q = q.where(ZoneVisit.camera_id == camera_id)
    rows = (await session.execute(q)).scalars().all()
    return [
        {
            "id": r.id,
            "camera_id": r.camera_id,
            "zone_name": r.zone_name,
            "track_id": r.track_id,
            "entered_at": r.entered_at.isoformat() if r.entered_at else None,
            "exited_at": r.exited_at.isoformat() if r.exited_at else None,
            "duration_seconds": round(r.duration_seconds, 1) if r.duration_seconds is not None else None,
            "completed": r.completed,
            "exit_reason": r.exit_reason,
        }
        for r in rows
    ]


@router.get("/alerts")
async def report_alerts(
    days: int = Query(default=7, ge=1, le=90),
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    rows = (
        await session.execute(
            select(Alert).where(Alert.triggered_at >= _since(days)).order_by(Alert.triggered_at.desc()).limit(500)
        )
    ).scalars().all()
    return [
        {
            "id": r.id,
            "camera_id": r.camera_id,
            "alert_type": r.alert_type,
            "severity": r.severity,
            "status": r.status,
            "message": r.message,
            "triggered_at": r.triggered_at.isoformat() if r.triggered_at else None,
            "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
        }
        for r in rows
    ]


@router.get("/export")
async def export_csv(
    report_type: str = Query(default="summary", pattern="^(summary|crossings|zones|alerts|camera-health)$"),
    days: int = Query(default=7, ge=1, le=90),
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    cm=Depends(get_camera_manager),
    user=Depends(require_role(["administrator", "operator"])),
):
    output = io.StringIO()
    writer = csv.writer(output)

    if report_type == "summary":
        data = await report_summary(days=days, session=session, cm=cm, user=user)
        writer.writerow(["metric", "value"])
        for k, v in data.items():
            writer.writerow([_escape_formula(k), _escape_formula(v)])
    elif report_type == "crossings":
        rows = await report_crossings(days=days, camera_id=camera_id, session=session, user=user)
        writer.writerow(["id", "camera_id", "session_id", "line_id", "track_id", "direction", "timestamp"])
        for r in rows:
            writer.writerow([_escape_formula(r[c]) for c in ["id", "camera_id", "session_id", "line_id", "track_id", "direction", "timestamp"]])
    elif report_type == "zones":
        rows = await report_zones(days=days, camera_id=camera_id, session=session, user=user)
        writer.writerow(["id", "camera_id", "zone_name", "track_id", "entered_at", "exited_at", "duration_seconds", "completed", "exit_reason"])
        for r in rows:
            writer.writerow([_escape_formula(r[c]) for c in ["id", "camera_id", "zone_name", "track_id", "entered_at", "exited_at", "duration_seconds", "completed", "exit_reason"]])
    elif report_type == "alerts":
        rows = await report_alerts(days=days, session=session, user=user)
        writer.writerow(["id", "camera_id", "alert_type", "severity", "status", "message", "triggered_at", "resolved_at"])
        for r in rows:
            writer.writerow([_escape_formula(r[c]) for c in ["id", "camera_id", "alert_type", "severity", "status", "message", "triggered_at", "resolved_at"]])
    else:
        events = (
            await session.execute(
                select(CameraHealthEvent).where(CameraHealthEvent.created_at >= _since(days)).order_by(CameraHealthEvent.created_at.desc()).limit(500)
            )
        ).scalars().all()
        writer.writerow(["id", "camera_id", "event_type", "message", "created_at"])
        for e in events:
            writer.writerow([_escape_formula(e.id), _escape_formula(e.camera_id), _escape_formula(e.event_type), _escape_formula(e.message), _escape_formula(e.created_at.isoformat() if e.created_at else "")])

    output.seek(0)
    filename = f"visiontrack_{report_type}_{days}d.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
