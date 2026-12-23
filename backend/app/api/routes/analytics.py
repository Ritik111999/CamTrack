"""Analytics routes backed by real database queries and live camera workers."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user, require_role
from app.config import settings
from app.core.database import get_session
from app.models.database import (
    Alert,
    Camera,
    CrossingEvent,
    OccupancyAdjustment,
    PhysicalArea,
    ZoneVisit,
)
from app.services.camera_manager import CameraManager

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _get_tz(tz_name: Optional[str]) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name or settings.default_timezone)
    except Exception:
        return ZoneInfo("UTC")


def _today_bounds_utc(tz_name: Optional[str]):
    tz = _get_tz(tz_name)
    now_local = datetime.now(tz)
    start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    return start_local.astimezone(timezone.utc), now_local.astimezone(timezone.utc)


def _range_bounds(days: int = 1, start: Optional[str] = None, end: Optional[str] = None):
    now = datetime.now(timezone.utc)
    if start:
        try:
            s = datetime.fromisoformat(start.replace("Z", "+00:00"))
            if s.tzinfo is None:
                s = s.replace(tzinfo=timezone.utc)
        except Exception:
            s = now - timedelta(days=days)
    else:
        s = now - timedelta(days=days)
    if end:
        try:
            e = datetime.fromisoformat(end.replace("Z", "+00:00"))
            if e.tzinfo is None:
                e = e.replace(tzinfo=timezone.utc)
        except Exception:
            e = now
    else:
        e = now
    return s, e


@router.get("/summary")
async def summary(
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    cm: CameraManager = Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    workers = cm.list_workers()
    visible = 0
    fps_vals = []
    online = 0
    for cid, w in workers.items():
        if camera_id and cid != camera_id:
            continue
        metrics = w.get_metrics()
        tracks = w.get_tracks()
        visible += sum(1 for t in tracks if t.get("status") == "active")
        if metrics and metrics.capture_fps > 0:
            fps_vals.append(metrics.capture_fps)
        if w.status() == "online":
            online += 1

    start_utc, _ = _today_bounds_utc(settings.default_timezone)
    entry_q = select(func.count(CrossingEvent.id)).where(
        CrossingEvent.direction == "entry",
        CrossingEvent.timestamp >= start_utc,
    )
    exit_q = select(func.count(CrossingEvent.id)).where(
        CrossingEvent.direction == "exit",
        CrossingEvent.timestamp >= start_utc,
    )
    if camera_id:
        entry_q = entry_q.where(CrossingEvent.camera_id == camera_id)
        exit_q = exit_q.where(CrossingEvent.camera_id == camera_id)

    today_entries = int((await session.execute(entry_q)).scalar() or 0)
    today_exits = int((await session.execute(exit_q)).scalar() or 0)

    # Estimated occupancy from crossings + physical area initial/adjustments
    init_occ = int((await session.execute(select(func.coalesce(func.sum(PhysicalArea.initial_occupancy), 0)))).scalar() or 0)
    manual_adj = int((await session.execute(select(func.coalesce(func.sum(OccupancyAdjustment.adjustment), 0)))).scalar() or 0)
    all_entries = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "entry"))).scalar() or 0)
    all_exits = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "exit"))).scalar() or 0)
    raw_occ = init_occ + all_entries - all_exits + manual_adj
    estimated_occupancy = max(0, raw_occ)
    occupancy_anomaly = raw_occ < 0

    # Avg dwell time today
    dwell_q = select(func.avg(ZoneVisit.duration_seconds)).where(
        ZoneVisit.duration_seconds.is_not(None),
        ZoneVisit.entered_at >= start_utc,
    )
    if camera_id:
        dwell_q = dwell_q.where(ZoneVisit.camera_id == camera_id)
    avg_dwell = float((await session.execute(dwell_q)).scalar() or 0.0)

    # Active alerts
    alerts_q = select(func.count(Alert.id)).where(Alert.status == "active")
    if camera_id:
        alerts_q = alerts_q.where(Alert.camera_id == camera_id)
    active_alerts = int((await session.execute(alerts_q)).scalar() or 0)

    total_cameras = int((await session.execute(select(func.count(Camera.id)))).scalar() or 0)

    return {
        "visible_people": visible,
        "today_entries": today_entries,
        "today_exits": today_exits,
        "estimated_occupancy": estimated_occupancy if (all_entries or all_exits or init_occ) else visible,
        "occupancy_anomaly": occupancy_anomaly,
        "peak_occupancy": max(estimated_occupancy, visible),
        "average_dwell_time_seconds": round(avg_dwell, 1),
        "online_cameras": online,
        "total_cameras": total_cameras,
        "active_alerts": active_alerts,
        "fps": round(sum(fps_vals) / len(fps_vals), 2) if fps_vals else 0.0,
    }


@router.get("/traffic")
async def traffic(
    days: int = Query(default=1, ge=1, le=90),
    camera_id: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    s, e = _range_bounds(days=days, start=start, end=end)
    q = select(CrossingEvent).where(CrossingEvent.timestamp >= s, CrossingEvent.timestamp <= e)
    if camera_id:
        q = q.where(CrossingEvent.camera_id == camera_id)
    rows = (await session.execute(q)).scalars().all()
    tz = _get_tz(settings.default_timezone)
    buckets = defaultdict(lambda: {"entries": 0, "exits": 0})
    for ev in rows:
        ts = ev.timestamp if ev.timestamp.tzinfo else ev.timestamp.replace(tzinfo=timezone.utc)
        local = ts.astimezone(tz)
        key = local.strftime("%H:00") if days <= 2 else local.strftime("%Y-%m-%d")
        if ev.direction == "entry":
            buckets[key]["entries"] += 1
        else:
            buckets[key]["exits"] += 1

    if not buckets and days <= 2:
        # Provide clean zeroed 24-hour axis when no crossings exist yet
        return [{"hour": f"{h:02d}:00", "entries": 0, "exits": 0} for h in range(24)]

    return [
        {"hour": k, "entries": v["entries"], "exits": v["exits"]}
        for k, v in sorted(buckets.items())
    ]


@router.get("/occupancy")
async def occupancy(
    days: int = Query(default=1, ge=1, le=90),
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    s, e = _range_bounds(days=days)
    q = (
        select(CrossingEvent)
        .where(CrossingEvent.timestamp >= s, CrossingEvent.timestamp <= e)
        .order_by(CrossingEvent.timestamp.asc())
    )
    if camera_id:
        q = q.where(CrossingEvent.camera_id == camera_id)
    rows = (await session.execute(q)).scalars().all()
    tz = _get_tz(settings.default_timezone)
    running = 0
    buckets = {}
    for ev in rows:
        running += 1 if ev.direction == "entry" else -1
        ts = ev.timestamp if ev.timestamp.tzinfo else ev.timestamp.replace(tzinfo=timezone.utc)
        key = ts.astimezone(tz).strftime("%H:%M") if days <= 2 else ts.astimezone(tz).strftime("%Y-%m-%d")
        buckets[key] = max(0, running)
    return [{"timestamp": k, "estimated_occupancy": v} for k, v in buckets.items()]


@router.get("/dwell-time")
async def dwell_time(
    days: int = Query(default=7, ge=1, le=90),
    camera_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    s, e = _range_bounds(days=days)
    q = select(
        ZoneVisit.zone_name,
        func.count(ZoneVisit.id),
        func.avg(ZoneVisit.duration_seconds),
        func.max(ZoneVisit.duration_seconds),
    ).where(ZoneVisit.entered_at >= s, ZoneVisit.entered_at <= e)
    if camera_id:
        q = q.where(ZoneVisit.camera_id == camera_id)
    q = q.group_by(ZoneVisit.zone_name)
    rows = (await session.execute(q)).all()
    return [
        {
            "zone_name": r[0],
            "visits": int(r[1] or 0),
            "average_dwell_seconds": round(float(r[2] or 0.0), 1),
            "max_dwell_seconds": round(float(r[3] or 0.0), 1),
        }
        for r in rows
    ]


@router.get("/heatmap")
async def heatmap(
    camera_id: str,
    cm: CameraManager = Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        return {"grid": [], "width": 0, "height": 0}
    grid = worker.heatmap_service.get_grid_normalized()
    return {
        "grid": grid.tolist(),
        "width": int(grid.shape[0]),
        "height": int(grid.shape[1]),
        "note": "Heatmap represents activity in the camera image plane and is affected by camera perspective.",
    }


@router.get("/heatmap/camera/{camera_id}/png")
async def heatmap_png(
    camera_id: str,
    cm: CameraManager = Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    png_bytes = worker.heatmap_service.to_png(width=640, height=480)
    return Response(content=png_bytes, media_type="image/png")


@router.delete("/heatmap/{camera_id}")
async def reset_heatmap(
    camera_id: str,
    cm: CameraManager = Depends(get_camera_manager),
    user=Depends(require_role(["administrator", "operator"])),
):
    worker = cm.get_worker(camera_id)
    if worker:
        worker.heatmap_service.reset()
    return {"ok": True}


@router.get("/camera-health")
async def camera_health(
    session: AsyncSession = Depends(get_session),
    cm: CameraManager = Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    cams = (await session.execute(select(Camera).order_by(Camera.name.asc()))).scalars().all()
    out = []
    for c in cams:
        w = cm.get_worker(c.id)
        m = w.get_metrics() if w else None
        out.append({
            "camera_id": c.id,
            "name": c.name,
            "status": w.status() if w else c.status,
            "fps": m.capture_fps if m else 0.0,
            "inference_latency_ms": m.inference_latency_ms if m else 0.0,
            "dropped_frames": m.dropped_frames if m else 0,
            "reconnect_count": m.reconnect_count if m else 0,
            "stale": w.is_stale() if w else True,
            "last_connected_at": c.last_connected_at.isoformat() if c.last_connected_at else None,
        })
    return out
