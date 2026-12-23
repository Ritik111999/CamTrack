"""Tracking activity routes with live + persisted session history."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user
from app.core.database import get_session
from app.models.database import CrossingEvent, PersonTrack, ZoneVisit

router = APIRouter(prefix="/tracks", tags=["tracking"])


def _ts_iso(val):
    if isinstance(val, (int, float)):
        return datetime.fromtimestamp(val, tz=timezone.utc).isoformat()
    if isinstance(val, datetime):
        return val.isoformat()
    return val


@router.get("")
async def list_tracks(
    camera_id: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    rows = []
    # Live tracks first (if camera running)
    live_keys = set()
    for cid, worker in cm.list_workers().items():
        if camera_id and cid != camera_id:
            continue
        for t in worker.get_tracks():
            if status and t.get("status") != status:
                continue
            if search and search not in str(t.get("track_id")):
                continue
            key = (cid, t.get("session_id"), t.get("track_id"))
            live_keys.add(key)
            rows.append({
                "camera_id": cid,
                "session_id": t.get("session_id"),
                "track_id": t.get("track_id"),
                "first_seen": _ts_iso(t.get("first_seen")),
                "last_seen": _ts_iso(t.get("last_seen")),
                "confidence": t.get("confidence", 0.0),
                "visible_duration_seconds": t.get("visible_duration_seconds", 0.0),
                "current_zone": t.get("current_zone"),
                "movement_direction": t.get("movement_direction"),
                "status": t.get("status", "active"),
                "entries": 0,
                "exits": 0,
            })

    # Supplement with historical DB tracks
    q = select(PersonTrack).order_by(PersonTrack.last_seen.desc()).limit(limit)
    if camera_id:
        q = q.where(PersonTrack.camera_id == camera_id)
    if status:
        q = q.where(PersonTrack.status == status)
    db_tracks = (await session.execute(q)).scalars().all()
    for dt in db_tracks:
        if search and search not in str(dt.track_id):
            continue
        key = (dt.camera_id, dt.session_id, dt.track_id)
        if key in live_keys:
            continue
        ec = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.track_id_db == dt.id, CrossingEvent.direction == "entry"))).scalar() or 0)
        xc = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.track_id_db == dt.id, CrossingEvent.direction == "exit"))).scalar() or 0)
        rows.append({
            "id": dt.id,
            "camera_id": dt.camera_id,
            "session_id": dt.session_id,
            "track_id": dt.track_id,
            "first_seen": _ts_iso(dt.first_seen),
            "last_seen": _ts_iso(dt.last_seen),
            "confidence": dt.confidence,
            "visible_duration_seconds": dt.visible_duration_seconds,
            "current_zone": dt.current_zone,
            "movement_direction": dt.movement_direction,
            "status": dt.status,
            "entries": ec,
            "exits": xc,
        })
    return rows[:limit]


@router.get("/active")
async def active_tracks(
    camera_id: Optional[str] = None,
    cm=Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    out = []
    for cid, worker in cm.list_workers().items():
        if camera_id and cid != camera_id:
            continue
        for t in worker.get_tracks():
            if t.get("status") == "active":
                out.append({**t, "first_seen": _ts_iso(t.get("first_seen")), "last_seen": _ts_iso(t.get("last_seen"))})
    return out


@router.get("/{track_id}")
async def get_track(
    track_id: int,
    camera_id: str,
    cm=Depends(get_camera_manager),
    user=Depends(get_current_user),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    track = worker.get_track(track_id)
    if not track:
        raise HTTPException(status_code=404, detail="Track not found")
    return track


@router.get("/{track_id}/events")
async def track_events(
    track_id: int,
    camera_id: Optional[str] = None,
    session_id: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    cq = select(CrossingEvent).where(CrossingEvent.track_id == track_id).order_by(CrossingEvent.timestamp.asc())
    vq = select(ZoneVisit).where(ZoneVisit.track_id == track_id).order_by(ZoneVisit.entered_at.asc())
    if camera_id:
        cq = cq.where(CrossingEvent.camera_id == camera_id)
        vq = vq.where(ZoneVisit.camera_id == camera_id)
    if session_id:
        cq = cq.where(CrossingEvent.session_id == session_id)
        vq = vq.where(ZoneVisit.session_id == session_id)

    crossings = (await session.execute(cq)).scalars().all()
    visits = (await session.execute(vq)).scalars().all()
    return {
        "crossings": [
            {
                "id": c.id,
                "line_id": c.line_id,
                "direction": c.direction,
                "timestamp": _ts_iso(c.timestamp),
            }
            for c in crossings
        ],
        "zone_visits": [
            {
                "id": v.id,
                "zone_name": v.zone_name,
                "entered_at": _ts_iso(v.entered_at),
                "exited_at": _ts_iso(v.exited_at),
                "duration_seconds": v.duration_seconds,
                "completed": v.completed,
                "exit_reason": v.exit_reason,
            }
            for v in visits
        ],
    }
