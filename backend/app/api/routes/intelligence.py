"""REST endpoints for VisionTrack AI zero-training advanced live intelligence features."""

import asyncio
from typing import Dict, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user
from app.services.open_vocab_service import export_optimized_model
from app.services.spatial_analytics import CameraHealthDiagnostics

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


def _get_worker(camera_id: str):
    cm = get_camera_manager()
    worker = cm.get_worker(camera_id)
    if worker is None:
        raise HTTPException(status_code=404, detail="Camera is not currently running.")
    return worker


class IntelligenceConfigUpdate(BaseModel):
    privacy_mode: Optional[str] = None  # off | head_blur | full_blur | pixelate | silhouette
    show_hands: Optional[bool] = None
    show_flow: Optional[bool] = None
    show_ergonomics: Optional[bool] = None
    show_gaze: Optional[bool] = None
    show_reps: Optional[bool] = None
    rep_mode: Optional[str] = None  # arm_wave | elbow_curl | squat
    show_ghost: Optional[bool] = None
    sahi_boost: Optional[bool] = None
    fatigue_enabled: Optional[bool] = None
    show_commentary: Optional[bool] = None
    llm_improv: Optional[bool] = None
    tailgate_window_s: Optional[float] = None
    line_rules: Optional[Dict[str, str]] = None


class HomographyPayload(BaseModel):
    points_norm: Optional[List[List[float]]] = None  # 4 [[x,y], ...] corners
    floor_width_m: float = 4.0
    floor_height_m: float = 6.0
    meter_per_pixel: Optional[float] = None
    reset: bool = False


class PromptPayload(BaseModel):
    prompts: List[str] = []


class ClickTrackPayload(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    label: str = "Object"
    clear: bool = False


class VLMPayload(BaseModel):
    prompt: Optional[str] = None
    model: Optional[str] = None


class ExportPayload(BaseModel):
    format: str = "onnx"  # onnx | coreml


@router.get("/{camera_id}/state")
async def get_intelligence_state(camera_id: str, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    return worker.get_intelligence_state()


@router.patch("/{camera_id}/config")
async def update_intelligence_config(
    camera_id: str,
    payload: IntelligenceConfigUpdate,
    user=Depends(get_current_user),
):
    worker = _get_worker(camera_id)
    if payload.privacy_mode is not None and payload.privacy_mode in {"off", "head_blur", "full_blur", "pixelate", "silhouette"}:
        worker.privacy_mode = payload.privacy_mode
        worker.head_blur = payload.privacy_mode == "head_blur"
        worker.privacy_blur = payload.privacy_mode == "full_blur"
    if payload.show_hands is not None:
        worker.show_hands = payload.show_hands
    if payload.show_flow is not None:
        worker.show_flow = payload.show_flow
        if not payload.show_flow:
            worker.optical_flow.reset()
    if payload.show_ergonomics is not None:
        worker.show_ergonomics = payload.show_ergonomics
    if payload.show_gaze is not None:
        worker.show_gaze = payload.show_gaze
    if payload.show_reps is not None:
        worker.show_reps = payload.show_reps
    if payload.rep_mode in {"arm_wave", "elbow_curl", "squat"}:
        worker.rep_counter.mode = payload.rep_mode
    if payload.show_ghost is not None:
        worker.show_ghost = payload.show_ghost
    if payload.sahi_boost is not None:
        worker.sahi_boost = payload.sahi_boost
    if payload.fatigue_enabled is not None:
        worker.fatigue_enabled = payload.fatigue_enabled
        if not payload.fatigue_enabled:
            worker.fatigue_monitor.last_metrics = {
                **worker.fatigue_monitor.last_metrics,
                "enabled": False,
                "state": "off",
            }
    if payload.tailgate_window_s is not None:
        worker.tailgate_detector.window_seconds = max(0.3, min(10.0, float(payload.tailgate_window_s)))
    if payload.show_commentary is not None:
        worker.action_narrator.show_commentary = payload.show_commentary
    if payload.llm_improv is not None:
        worker.action_narrator.llm_enabled = payload.llm_improv
        if payload.llm_improv:
            worker.action_narrator._llm_available = None
    if payload.line_rules:
        for lid, mode in payload.line_rules.items():
            worker.wrong_way_detector.set_rule(lid, mode)
    return worker.get_intelligence_state()


@router.post("/{camera_id}/calibrate")
async def calibrate_homography(
    camera_id: str,
    payload: HomographyPayload,
    user=Depends(get_current_user),
):
    worker = _get_worker(camera_id)
    if payload.reset:
        worker.homography.clear()
        return {"ok": True, "message": "Calibration cleared", "homography": worker.homography.to_dict()}
    if payload.meter_per_pixel is not None:
        worker.homography.set_meter_per_pixel(payload.meter_per_pixel)
    if payload.points_norm:
        pts = [(float(p[0]), float(p[1])) for p in payload.points_norm if len(p) == 2]
        ok, msg = worker.homography.set_homography(pts, payload.floor_width_m, payload.floor_height_m)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg, "homography": worker.homography.to_dict()}
    return {"ok": True, "message": "Speed scale updated", "homography": worker.homography.to_dict()}


@router.post("/{camera_id}/suggest-privacy")
async def suggest_privacy_zones(camera_id: str, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    with worker._frame_lock:
        frame = worker._latest_frame.copy() if worker._latest_frame is not None else None
    if frame is None:
        raise HTTPException(status_code=409, detail="No live frame available yet.")
    suggestions = await asyncio.to_thread(CameraHealthDiagnostics.suggest_privacy_zones, frame)
    return {"suggestions": suggestions}


@router.post("/{camera_id}/prompt-detect")
async def set_prompt_detection(camera_id: str, payload: PromptPayload, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    return worker.open_vocab.set_prompts(payload.prompts)


@router.post("/{camera_id}/click-track")
async def click_track_object(camera_id: str, payload: ClickTrackPayload, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    if payload.clear:
        worker.click_tracker.clear()
        return {"active": False, "message": "Unlocked object target"}
    if payload.x is None or payload.y is None:
        raise HTTPException(status_code=400, detail="Normalized coordinates x and y are required.")
    with worker._frame_lock:
        frame = worker._latest_frame.copy() if worker._latest_frame is not None else None
    if frame is None:
        raise HTTPException(status_code=409, detail="No live frame available yet.")
    return await asyncio.to_thread(worker.click_tracker.lock_at_point, frame, float(payload.x), float(payload.y), payload.label)


@router.post("/{camera_id}/reps/reset")
async def reset_rep_counter(camera_id: str, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    worker.rep_counter.reset()
    return {"ok": True, "rep_total": 0}


@router.get("/{camera_id}/vlm/status")
async def vlm_status(camera_id: str, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    return await asyncio.to_thread(worker.vlm_service.get_status)


@router.post("/{camera_id}/vlm/describe")
async def vlm_describe_scene(camera_id: str, payload: VLMPayload = Body(default=VLMPayload()), user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    with worker._frame_lock:
        frame = worker._latest_frame.copy() if worker._latest_frame is not None else None
    if frame is None:
        raise HTTPException(status_code=409, detail="No live frame available yet.")
    return await asyncio.to_thread(worker.vlm_service.describe_scene, frame, payload.prompt, payload.model, "manual")


@router.post("/{camera_id}/vlm/ask")
async def vlm_ask(camera_id: str, payload: VLMPayload, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    with worker._frame_lock:
        frame = worker._latest_frame.copy() if worker._latest_frame is not None else None
    events = [
        e["message"]
        for e in list(worker.tailgate_detector.events) + list(worker.wrong_way_detector.events)
    ]
    return await asyncio.to_thread(worker.vlm_service.ask_over_captions_or_frame, payload.prompt or "", frame, events)


@router.post("/{camera_id}/replay")
async def create_instant_replay(camera_id: str, user=Depends(get_current_user)):
    """Save the rolling 10-second in-memory buffer to an MP4 and return a playable URL."""
    worker = _get_worker(camera_id)
    info = await asyncio.to_thread(worker.clip_recorder.save_clip, camera_id, "instant_replay")
    if not info:
        raise HTTPException(status_code=409, detail="Replay buffer needs at least 2 buffered frames yet.")
    return {**info, "url": f"/api/v1/cameras/{camera_id}/clips/{info['filename']}"}


@router.post("/{camera_id}/export-model")
async def export_model(camera_id: str, payload: ExportPayload, user=Depends(get_current_user)):
    worker = _get_worker(camera_id)
    return await asyncio.to_thread(export_optimized_model, worker.model_name, payload.format)
