"""Camera management routes with credential encryption, URL validation, and live lifecycle."""

import json
from datetime import datetime, timezone
from typing import List, Optional

import cv2
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager, get_streaming_service
from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.core.security import (
    decode_access_token,
    decrypt_secret,
    encrypt_secret,
    inject_stream_credentials,
    mask_stream_url,
    validate_stream_url,
)
from app.models.database import (
    AuditLog,
    Camera,
    CountingLine,
    CrossingEvent,
    Zone,
)
from app.schemas.api import (
    CameraCreate,
    CameraRead,
    CameraStatusRead,
    CameraUpdate,
    OverlayUpdate,
)
from app.services.camera_worker import LineConfig, ZoneConfig
from app.services.event_bus import publish_from_thread

router = APIRouter(prefix="/cameras", tags=["cameras"])


def _build_source(cam: Camera) -> str:
    """Resolve OpenCV source safely (internal only — never return or log result)."""
    if cam.device_index is not None:
        return str(cam.device_index)
    url = cam.stream_url or ""
    pw = decrypt_secret(cam.password_hash)
    if cam.username and pw:
        return inject_stream_credentials(url, cam.username, pw)
    return url


async def _load_worker_configs(session: AsyncSession, camera_id: str):
    lines_res = await session.execute(
        select(CountingLine).where(CountingLine.camera_id == camera_id)
    )
    line_cfgs = [
        LineConfig(
            id=l.id,
            name=l.name,
            point_a=(l.point_a_x, l.point_a_y),
            point_b=(l.point_b_x, l.point_b_y),
            entry_side_label=l.entry_side_label,
            exit_side_label=l.exit_side_label,
            reversed=l.reversed,
            enabled=l.enabled,
            dead_zone=l.dead_zone,
            stability_frames=l.stability_frames,
        )
        for l in lines_res.scalars().all()
    ]

    zones_res = await session.execute(
        select(Zone).where(Zone.camera_id == camera_id)
    )
    zone_cfgs = []
    for z in zones_res.scalars().all():
        try:
            raw_poly = json.loads(z.polygon)
            poly = [(float(p[0]), float(p[1])) for p in raw_poly]
        except Exception:
            continue
        zone_cfgs.append(
            ZoneConfig(
                id=z.id,
                name=z.name,
                zone_type=z.zone_type,
                color=z.color,
                polygon=poly,
                max_occupancy=z.max_occupancy,
                max_dwell_time_seconds=z.max_dwell_time_seconds,
                alert_threshold=z.alert_threshold,
                alert_cooldown_seconds=z.alert_cooldown_seconds,
                enabled=z.enabled,
                boundary_tolerance=z.boundary_tolerance,
            )
        )

    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    entries = (
        await session.execute(
            select(func.count(CrossingEvent.id)).where(
                CrossingEvent.camera_id == camera_id,
                CrossingEvent.direction == "entry",
                CrossingEvent.timestamp >= today_start,
            )
        )
    ).scalar() or 0
    exits = (
        await session.execute(
            select(func.count(CrossingEvent.id)).where(
                CrossingEvent.camera_id == camera_id,
                CrossingEvent.direction == "exit",
                CrossingEvent.timestamp >= today_start,
            )
        )
    ).scalar() or 0

    return line_cfgs, zone_cfgs, int(entries), int(exits)


@router.get("", response_model=List[CameraRead])
async def list_cameras(
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    result = await session.execute(select(Camera).order_by(Camera.created_at.desc()))
    return result.scalars().all()


@router.post("", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
async def create_camera(
    data: CameraCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    if data.camera_type in {"webcam", "usb"}:
        device_index = 0 if data.device_index is None else data.device_index
        stream_url = None
    else:
        device_index = data.device_index
        stream_url = data.stream_url
        ok, msg = validate_stream_url(stream_url, data.camera_type)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)

    enc_pw = encrypt_secret(data.password) if data.password else None
    cam = Camera(
        name=data.name,
        location=data.location,
        description=data.description,
        camera_type=data.camera_type,
        device_index=device_index,
        stream_url=mask_stream_url(stream_url) if data.password else stream_url,
        username=data.username,
        password_hash=enc_pw,
        resolution=data.resolution,
        target_fps=data.target_fps,
        detection_confidence=data.detection_confidence,
        model_name=data.model_name,
        timezone=data.timezone,
        enabled=data.enabled,
        status="stopped",
    )
    session.add(cam)
    await session.flush()
    session.add(
        AuditLog(
            user_id=user.id,
            action="camera_created",
            entity_type="camera",
            entity_id=cam.id,
            details=f"Camera '{cam.name}' ({cam.camera_type}) created",
        )
    )
    await session.commit()
    await session.refresh(cam)
    return cam


@router.get("/{camera_id}", response_model=CameraRead)
async def get_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return cam


@router.patch("/{camera_id}", response_model=CameraRead)
async def update_camera(
    camera_id: str,
    data: CameraUpdate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    update = data.model_dump(exclude_unset=True)
    if "stream_url" in update and update["stream_url"]:
        ctype = update.get("camera_type", cam.camera_type)
        ok, msg = validate_stream_url(update["stream_url"], ctype)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
    if "password" in update:
        pw = update.pop("password")
        if pw:
            cam.password_hash = encrypt_secret(pw)
    for k, v in update.items():
        setattr(cam, k, v)
    await session.commit()
    await session.refresh(cam)
    return cam


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
    ss=Depends(get_streaming_service),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    cm.stop_camera(camera_id)
    ss.unregister(camera_id)
    await session.delete(cam)
    await session.commit()
    return None


@router.post("/{camera_id}/test")
async def test_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    # If already running, report live status rather than fighting for the device handle
    if cm.is_running(camera_id):
        m = cm.get_metrics(camera_id)
        return {
            "ok": True,
            "status": cm.status(camera_id) or "online",
            "resolution": m.resolution if m else cam.resolution,
            "detail": "Camera is currently active and streaming",
        }
    cap = None
    try:
        import platform

        if cam.device_index is not None:
            if platform.system() == "Darwin":
                cap = cv2.VideoCapture(cam.device_index, cv2.CAP_AVFOUNDATION)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(cam.device_index)
            else:
                cap = cv2.VideoCapture(cam.device_index)
        else:
            cap = cv2.VideoCapture(_build_source(cam))
        ok = cap is not None and cap.isOpened()
        res_str = None
        if ok:
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                res_str = f"{w}x{h}"
            else:
                ok = False
    except Exception:
        ok = False
        res_str = None
    finally:
        if cap is not None:
            cap.release()
    if ok:
        return {"ok": True, "status": "online", "resolution": res_str}
    return {"ok": False, "status": "error", "detail": "Cannot open camera stream or read frame"}


@router.post("/{camera_id}/start")
async def start_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
    ss=Depends(get_streaming_service),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if not cam.enabled:
        raise HTTPException(status_code=400, detail="Camera is disabled. Enable it before starting.")

    # Warn/prevent two cameras competing for the exact same local webcam device handle
    if cam.device_index is not None:
        for other_id, other_worker in cm.list_workers().items():
            if other_id != camera_id and other_worker.device_index == cam.device_index and other_worker.is_running():
                raise HTTPException(
                    status_code=409,
                    detail=f"Webcam device {cam.device_index} is already in use by another running camera. Stop it first.",
                )

    line_cfgs, zone_cfgs, entries, exits = await _load_worker_configs(session, camera_id)
    source = _build_source(cam)

    ok = cm.start_camera(
        camera_id=camera_id,
        source=source,
        device_index=cam.device_index,
        target_fps=cam.target_fps,
        conf=cam.detection_confidence,
        model_name=cam.model_name,
        on_event=publish_from_thread,
        lines=line_cfgs,
        zones=zone_cfgs,
        resolution=cam.resolution,
        initial_entries=entries,
        initial_exits=exits,
    )
    if ok:
        ss.register(camera_id, lambda cid=camera_id: cm.get_frame(cid))
        cam.status = "connecting"
    else:
        cam.status = "error"
    await session.commit()
    return {"ok": ok, "status": cam.status}


@router.post("/{camera_id}/stop")
async def stop_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
    ss=Depends(get_streaming_service),
):
    cm.stop_camera(camera_id)
    ss.unregister(camera_id)
    cam = await session.get(Camera, camera_id)
    if cam:
        cam.status = "stopped"
        await session.commit()
    return {"ok": True, "status": "stopped"}


@router.post("/{camera_id}/restart")
async def restart_camera(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
    ss=Depends(get_streaming_service),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    line_cfgs, zone_cfgs, entries, exits = await _load_worker_configs(session, camera_id)
    source = _build_source(cam)

    ok = cm.restart_camera(
        camera_id=camera_id,
        source=source,
        device_index=cam.device_index,
        target_fps=cam.target_fps,
        conf=cam.detection_confidence,
        model_name=cam.model_name,
        on_event=publish_from_thread,
        lines=line_cfgs,
        zones=zone_cfgs,
        resolution=cam.resolution,
        initial_entries=entries,
        initial_exits=exits,
    )
    if ok:
        ss.register(camera_id, lambda cid=camera_id: cm.get_frame(cid))
        cam.status = "connecting"
    else:
        cam.status = "error"
    await session.commit()
    return {"ok": ok, "status": cam.status}


@router.get("/{camera_id}/status", response_model=CameraStatusRead)
async def camera_status(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    worker = cm.get_worker(camera_id)
    metrics = worker.get_metrics() if worker else None
    tracks = worker.get_tracks() if worker else []
    visible = sum(1 for t in tracks if t.get("status") == "active")
    return CameraStatusRead(
        id=cam.id,
        name=cam.name,
        status=worker.status() if worker else cam.status,
        enabled=cam.enabled,
        visible_people=visible,
        entries=worker.entries_count if worker else 0,
        exits=worker.exits_count if worker else 0,
        fps=metrics.capture_fps if metrics else 0.0,
        inference_fps=metrics.inference_fps if metrics else 0.0,
        inference_latency_ms=metrics.inference_latency_ms if metrics else 0.0,
        resolution=(metrics.resolution or cam.resolution) if metrics else cam.resolution,
        dropped_frames=metrics.dropped_frames if metrics else 0,
        reconnect_count=metrics.reconnect_count if metrics else 0,
        stale=worker.is_stale() if worker else True,
        last_connected_at=cam.last_connected_at,
    )


@router.get("/{camera_id}/overlays")
async def get_overlays(
    camera_id: str,
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        return {
            "show_boxes": True, "show_ids": True, "show_confidence": True,
            "show_trails": True, "show_dwell": True, "show_zones": True,
            "show_lines": True, "show_heatmap": False, "privacy_blur": False,
            "head_blur": False, "skeleton_only": False, "show_proximity": False,
            "show_objects": True, "show_motion": False, "show_status": True, "show_hands": False,
        }
    return worker.get_overlays()


@router.patch("/{camera_id}/overlays")
async def update_overlays(
    camera_id: str,
    data: OverlayUpdate,
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    flags = data.model_dump(exclude_unset=True)
    worker.set_overlays(**flags)
    return worker.get_overlays()


@router.get("/{camera_id}/tuning")
async def get_tuning(
    camera_id: str,
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        return {
            "confidence": 0.42,
            "min_confirm_frames": 5,
            "pose_verify_enabled": True,
            "show_tentative": False,
            "highlight_track_id": None,
            "tracked_ids": [],
            "focus_only": False,
            "focus_style": "spotlight",
            "model_name": None,
            "device": None,
        }
    return worker.get_tuning()


@router.patch("/{camera_id}/tuning")
async def update_tuning(
    camera_id: str,
    payload: dict = Body(...),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    return worker.set_tuning(
        confidence=payload.get("confidence"),
        min_confirm_frames=payload.get("min_confirm_frames"),
        pose_verify_enabled=payload.get("pose_verify_enabled"),
        show_tentative=payload.get("show_tentative"),
        highlight_track_id=payload.get("highlight_track_id", -999),
        tracked_ids=payload.get("tracked_ids"),
        focus_only=payload.get("focus_only"),
        focus_style=payload.get("focus_style"),
        tracker=payload.get("tracker"),
        auto_clip_on_alert=payload.get("auto_clip_on_alert"),
        color_filter=payload.get("color_filter"),
        motion_alert_threshold=payload.get("motion_alert_threshold"),
    )


@router.get("/{camera_id}/crop/{track_id}")
async def camera_track_crop(
    camera_id: str,
    track_id: int,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None, alias="authorization"),
    cm=Depends(get_camera_manager),
):
    raw_token = token
    if not raw_token and authorization and authorization.startswith("Bearer "):
        raw_token = authorization.split(" ", 1)[1]
    if not raw_token or decode_access_token(raw_token) is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    track = worker.get_track(track_id)
    with worker._frame_lock:
        frame = worker._latest_frame.copy() if worker._latest_frame is not None else None
    if not track or frame is None or not track.get("bounding_box"):
        raise HTTPException(status_code=404, detail="Track crop unavailable")
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = track["bounding_box"]
    px, py = max(12.0, (x2 - x1) * 0.25), max(12.0, (y2 - y1) * 0.2)
    cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        raise HTTPException(status_code=404, detail="Empty crop")
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Encoding failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{camera_id}/candidates")
async def get_pending_candidates(
    camera_id: str,
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        return []
    return worker.get_pending_candidates()


@router.post("/{camera_id}/clips")
async def save_event_clip(
    camera_id: str,
    payload: dict = Body(default={}),
    user=Depends(require_role(["administrator", "operator"])),
    cm=Depends(get_camera_manager),
):
    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    reason = str(payload.get("reason") or "manual")
    clip = worker.clip_recorder.save_clip(camera_id, reason=reason)
    if not clip:
        raise HTTPException(status_code=400, detail="Not enough buffered frames yet (wait 2–3 seconds)")
    return clip


@router.get("/{camera_id}/clips")
async def list_event_clips(
    camera_id: str,
    user=Depends(get_current_user),
):
    from app.services.clip_recorder import ClipRecorder
    return ClipRecorder().list_clips(camera_id)


@router.get("/{camera_id}/clips/{filename}")
async def download_event_clip(
    camera_id: str,
    filename: str,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None, alias="authorization"),
):
    raw_token = token
    if not raw_token and authorization and authorization.startswith("Bearer "):
        raw_token = authorization.split(" ", 1)[1]
    if not raw_token or decode_access_token(raw_token) is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from app.services.clip_recorder import ClipRecorder
    path = ClipRecorder().get_clip_path(camera_id, filename)
    if not path:
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@router.delete("/{camera_id}/clips/{filename}", status_code=204)
async def delete_event_clip(
    camera_id: str,
    filename: str,
    user=Depends(require_role(["administrator", "operator"])),
):
    from app.services.clip_recorder import ClipRecorder
    ok = ClipRecorder().delete_clip(camera_id, filename)
    if not ok:
        raise HTTPException(status_code=404, detail="Clip not found")
    return None


@router.get("/{camera_id}/snapshot")
async def camera_snapshot(
    camera_id: str,
    user=Depends(get_current_user),
    cm=Depends(get_camera_manager),
):
    frame = cm.get_frame(camera_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="No live frame available")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Snapshot encoding failed")
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={"Content-Disposition": f"attachment; filename=visiontrack_{camera_id[:8]}.jpg"},
    )


@router.get("/{camera_id}/stream")
async def camera_stream(
    camera_id: str,
    token: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None, alias="authorization"),
    cm=Depends(get_camera_manager),
    ss=Depends(get_streaming_service),
):
    raw_token = token
    if not raw_token and authorization and authorization.startswith("Bearer "):
        raw_token = authorization.split(" ", 1)[1]
    if not raw_token or decode_access_token(raw_token) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")

    worker = cm.get_worker(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not running")
    ss.register(camera_id, lambda cid=camera_id: cm.get_frame(cid))
    return StreamingResponse(
        ss.mjpeg_generator(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
    )
