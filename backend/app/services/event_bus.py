"""Async event bus bridging worker threads to database persistence & WebSockets."""

import asyncio
import json
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.database import AsyncSessionLocal
from app.core.logging import get_logger
from app.models.database import (
    Alert,
    AlertRule,
    Camera,
    CameraHealthEvent,
    CameraSession,
    CrossingEvent,
    PersonTrack,
    ZoneVisit,
)

logger = get_logger(__name__)

_main_loop: Optional[asyncio.AbstractEventLoop] = None
_event_queue: Optional[asyncio.Queue] = None
_consumer_task: Optional[asyncio.Task] = None


def _to_dt(ts) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)
    return datetime.now(timezone.utc)


def start_event_bus(loop: asyncio.AbstractEventLoop) -> None:
    """Attach the event bus to the running FastAPI asyncio loop."""
    global _main_loop, _event_queue, _consumer_task
    _main_loop = loop
    _event_queue = asyncio.Queue(maxsize=2000)
    if _consumer_task is None or _consumer_task.done():
        _consumer_task = loop.create_task(_consume_events())
    logger.info("Event bus started")


async def stop_event_bus() -> None:
    global _consumer_task
    if _consumer_task and not _consumer_task.done():
        _consumer_task.cancel()
        try:
            await _consumer_task
        except asyncio.CancelledError:
            pass
    _consumer_task = None
    logger.info("Event bus stopped")


def publish_from_thread(event: dict) -> None:
    """Thread-safe enqueue called by CameraWorker threads."""
    if _main_loop is None or _event_queue is None:
        return
    try:
        _main_loop.call_soon_threadsafe(_safe_put, event)
    except RuntimeError:
        # Loop already closed during shutdown
        pass


def _safe_put(event: dict) -> None:
    if _event_queue is None:
        return
    try:
        _event_queue.put_nowait(event)
    except asyncio.QueueFull:
        # Drop lowest-priority high-frequency update rather than stalling workers
        if event.get("type") in {"detection_update", "tracking_update"}:
            return
        try:
            _event_queue.get_nowait()
            _event_queue.put_nowait(event)
        except Exception:
            pass


async def _consume_events() -> None:
    from app.api.routes.websocket import manager

    while True:
        try:
            event = await _event_queue.get()
        except asyncio.CancelledError:
            break
        try:
            etype = event.get("type", "")
            camera_id = event.get("camera_id")
            data = event.get("data") or {}

            # Persist important events (event-driven, never one row per frame)
            if etype in {
                "camera_status",
                "entry_event",
                "exit_event",
                "zone_enter",
                "zone_exit",
                "alert_created",
                "alert_resolved",
                "track_persisted",
            }:
                await _persist_event(etype, camera_id, data)

            # Broadcast live to subscribed WebSocket clients
            ws_msg = {
                "type": etype,
                "camera_id": camera_id,
                "data": data,
            }
            await manager.broadcast(ws_msg, camera_id=camera_id, event_type=etype)
        except Exception as exc:
            logger.error("Event bus error handling %s: %s", event.get("type"), exc)


async def _ensure_track(session, camera_id: str, session_id: str, track_id: int, ts: datetime, extra: dict) -> PersonTrack:
    q = await session.execute(
        select(PersonTrack).where(
            PersonTrack.camera_id == camera_id,
            PersonTrack.session_id == session_id,
            PersonTrack.track_id == int(track_id),
        )
    )
    track = q.scalar_one_or_none()
    if track is None:
        track = PersonTrack(
            camera_id=camera_id,
            session_id=session_id,
            track_id=int(track_id),
            first_seen=_to_dt(extra.get("first_seen", ts)),
            last_seen=ts,
            confidence=float(extra.get("confidence", 0.0)),
            bounding_box=json.dumps(extra["bounding_box"]) if extra.get("bounding_box") else None,
            foot_point_x=float(extra["foot_point"][0]) if extra.get("foot_point") else None,
            foot_point_y=float(extra["foot_point"][1]) if extra.get("foot_point") else None,
            visible_duration_seconds=float(extra.get("visible_duration_seconds", 0.0)),
            current_zone=extra.get("current_zone"),
            movement_direction=extra.get("movement_direction"),
            status=extra.get("status", "active"),
        )
        session.add(track)
        await session.flush()
    else:
        track.last_seen = ts
        if extra.get("confidence") is not None:
            track.confidence = float(extra["confidence"])
        if extra.get("bounding_box"):
            track.bounding_box = json.dumps(extra["bounding_box"])
        if extra.get("foot_point"):
            track.foot_point_x = float(extra["foot_point"][0])
            track.foot_point_y = float(extra["foot_point"][1])
        if extra.get("visible_duration_seconds") is not None:
            track.visible_duration_seconds = float(extra["visible_duration_seconds"])
        if "current_zone" in extra:
            track.current_zone = extra["current_zone"]
        if extra.get("movement_direction"):
            track.movement_direction = extra["movement_direction"]
        if extra.get("status"):
            track.status = extra["status"]
    return track


async def _ensure_session(session, camera_id: str, session_id: str, ts: datetime) -> None:
    if not session_id:
        return
    existing = await session.get(CameraSession, session_id)
    if existing is None:
        session.add(CameraSession(id=session_id, camera_id=camera_id, started_at=ts, is_active=True))
        await session.flush()


async def _persist_event(etype: str, camera_id: Optional[str], data: dict) -> None:
    ts = _to_dt(data.get("timestamp"))
    async with AsyncSessionLocal() as session:
        if etype == "camera_status" and camera_id:
            new_status = data.get("status", "offline")
            cam = await session.get(Camera, camera_id)
            if cam:
                cam.status = new_status
                if new_status == "online":
                    cam.last_connected_at = ts
            session_id = data.get("session_id")
            if new_status == "online" and session_id:
                await _ensure_session(session, camera_id, session_id, ts)
            elif new_status in {"stopped", "offline", "error"} and session_id:
                cs = await session.get(CameraSession, session_id)
                if cs:
                    cs.ended_at = ts
                    cs.is_active = False
            session.add(
                CameraHealthEvent(
                    camera_id=camera_id,
                    event_type=f"camera_{new_status}",
                    message=data.get("message") or f"Camera status changed to {new_status}",
                    created_at=ts,
                )
            )
            if new_status in {"offline", "error"}:
                session.add(
                    Alert(
                        camera_id=camera_id,
                        alert_type="camera_disconnected",
                        severity="warning" if new_status == "offline" else "critical",
                        status="active",
                        message=data.get("message") or f"Camera {cam.name if cam else camera_id} is {new_status}",
                        triggered_at=ts,
                    )
                )
            await session.commit()
            return

        if etype in {"entry_event", "exit_event"} and camera_id:
            session_id = data.get("session_id") or ""
            track_id = data.get("track_id")
            line_id = data.get("line_id")
            if not session_id or track_id is None or not line_id:
                return
            direction = "entry" if etype == "entry_event" else "exit"
            event_key = f"{camera_id}:{session_id}:{track_id}:{line_id}:{direction}:{int(ts.timestamp())}"
            await _ensure_session(session, camera_id, session_id, ts)
            track = await _ensure_track(session, camera_id, session_id, track_id, ts, data)
            fp = data.get("foot_point") or [None, None]
            session.add(
                CrossingEvent(
                    track_id_db=track.id,
                    line_id=line_id,
                    camera_id=camera_id,
                    session_id=session_id,
                    track_id=int(track_id),
                    direction=direction,
                    timestamp=ts,
                    event_key=event_key,
                    foot_point_x=fp[0] if fp[0] is not None else None,
                    foot_point_y=fp[1] if fp[1] is not None else None,
                )
            )
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()  # Idempotent duplicate suppression
            return

        if etype == "zone_enter" and camera_id:
            session_id = data.get("session_id") or ""
            track_id = data.get("track_id")
            zone_id = data.get("zone_id")
            if not session_id or track_id is None or not zone_id:
                return
            await _ensure_session(session, camera_id, session_id, ts)
            track = await _ensure_track(session, camera_id, session_id, track_id, ts, data)
            session.add(
                ZoneVisit(
                    track_id_db=track.id,
                    zone_id=zone_id,
                    camera_id=camera_id,
                    session_id=session_id,
                    track_id=int(track_id),
                    zone_name=data.get("zone_name", zone_id),
                    entered_at=ts,
                    completed=False,
                )
            )
            # Restricted/staff-only zone alert
            if data.get("zone_type") in {"restricted", "staff_only"}:
                session.add(
                    Alert(
                        camera_id=camera_id,
                        zone_id=zone_id,
                        alert_type="restricted_zone_entered",
                        severity="warning",
                        status="active",
                        message=f"Person #{track_id} detected inside {data.get('zone_name', 'restricted zone')}",
                        triggered_at=ts,
                    )
                )
            await session.commit()
            return

        if etype == "zone_exit" and camera_id:
            session_id = data.get("session_id") or ""
            track_id = data.get("track_id")
            zone_id = data.get("zone_id")
            if not session_id or track_id is None or not zone_id:
                return
            q = await session.execute(
                select(ZoneVisit)
                .where(
                    ZoneVisit.camera_id == camera_id,
                    ZoneVisit.session_id == session_id,
                    ZoneVisit.track_id == int(track_id),
                    ZoneVisit.zone_id == zone_id,
                    ZoneVisit.exited_at.is_(None),
                )
                .order_by(ZoneVisit.entered_at.desc())
                .limit(1)
            )
            visit = q.scalar_one_or_none()
            if visit:
                visit.exited_at = ts
                dur = data.get("duration_seconds")
                if dur is None and visit.entered_at:
                    entered = visit.entered_at if visit.entered_at.tzinfo else visit.entered_at.replace(tzinfo=timezone.utc)
                    dur = max(0.0, (ts - entered).total_seconds())
                visit.duration_seconds = dur
                visit.completed = data.get("exit_reason", "zone_exit") == "zone_exit"
                visit.exit_reason = data.get("exit_reason", "zone_exit")
                await session.commit()
            return

        if etype == "track_persisted" and camera_id:
            session_id = data.get("session_id") or ""
            track_id = data.get("track_id")
            if not session_id or track_id is None:
                return
            await _ensure_session(session, camera_id, session_id, ts)
            await _ensure_track(session, camera_id, session_id, track_id, ts, data)
            await session.commit()
            return

        if etype == "alert_created":
            alert = Alert(
                rule_id=data.get("rule_id"),
                camera_id=camera_id,
                zone_id=data.get("zone_id"),
                alert_type=data.get("alert_type", "general"),
                severity=data.get("severity", "warning"),
                status="active",
                message=data.get("message", "Alert triggered"),
                triggered_at=ts,
            )
            session.add(alert)
            await session.commit()
            return

        if etype == "alert_resolved" and data.get("alert_id"):
            alert = await session.get(Alert, data["alert_id"])
            if alert and alert.status == "active":
                alert.status = "resolved"
                alert.resolved_at = ts
                await session.commit()
