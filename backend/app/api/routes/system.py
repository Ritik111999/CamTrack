"""System health, runtime metrics, and configurable settings routes."""

import os
import platform
import resource
import shutil

from fastapi import APIRouter, Body, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user, require_role
from app.config import settings
from app.core.database import get_session
from app.models.database import AuditLog, SystemSetting
from app.services.detection_service import resolve_device

router = APIRouter(tags=["system"])


def _memory_usage_mb() -> float:
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports kilobytes
        if platform.system() == "Darwin":
            return round(rss / (1024 * 1024), 1)
        return round(rss / 1024, 1)
    except Exception:
        return 0.0


def _disk_free_gb() -> float:
    try:
        usage = shutil.disk_usage(".")
        return round(usage.free / (1024 ** 3), 1)
    except Exception:
        return 0.0


@router.get("/system/status")
async def system_status(cm=Depends(get_camera_manager), user=Depends(get_current_user)):
    workers = cm.list_workers()
    online = sum(1 for w in workers.values() if w.status() == "online")
    cpu_load = 0.0
    try:
        load1, _, _ = os.getloadavg()
        cpu_cores = os.cpu_count() or 1
        cpu_load = round(min(100.0, (load1 / cpu_cores) * 100.0), 1)
    except Exception:
        pass
    return {
        "app": "VisionTrack AI",
        "version": "1.0.0",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cameras_running": len(workers),
        "online_cameras": online,
        "requested_device": settings.device,
        "resolved_device": resolve_device(settings.device),
        "model": settings.model_name,
        "image_size": settings.image_size,
        "target_fps": settings.target_fps,
        "confidence_threshold": settings.confidence_threshold,
        "tracker": settings.tracker,
        "cpu_load_percent": cpu_load,
        "memory_mb": _memory_usage_mb(),
        "disk_free_gb": _disk_free_gb(),
    }


@router.get("/system/health")
async def system_health():
    return {"status": "ok"}


@router.get("/settings")
async def get_settings_api(
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    rows = (await session.execute(select(SystemSetting))).scalars().all()
    overrides = {r.key: r.value for r in rows}
    return {
        "model_name": overrides.get("model_name", settings.model_name),
        "image_size": int(overrides.get("image_size", settings.image_size)),
        "target_fps": int(overrides.get("target_fps", settings.target_fps)),
        "confidence_threshold": float(overrides.get("confidence_threshold", settings.confidence_threshold)),
        "device": overrides.get("device", settings.device),
        "resolved_device": resolve_device(overrides.get("device", settings.device)),
        "default_timezone": overrides.get("default_timezone", settings.default_timezone),
        "retention_days": int(overrides.get("retention_days", settings.retention_days)),
        "alert_webhook_enabled": overrides.get("alert_webhook_enabled", str(settings.alert_webhook_enabled)).lower() == "true",
        "alert_webhook_url": overrides.get("alert_webhook_url", settings.alert_webhook_url or ""),
    }


ALLOWED_SETTING_KEYS = {
    "model_name",
    "image_size",
    "target_fps",
    "confidence_threshold",
    "device",
    "default_timezone",
    "retention_days",
    "alert_webhook_enabled",
    "alert_webhook_url",
}


@router.patch("/settings")
async def update_settings_api(
    payload: dict = Body(...),
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    updated = {}
    for k, v in payload.items():
        if k not in ALLOWED_SETTING_KEYS:
            continue
        existing = await session.get(SystemSetting, k)
        val_str = str(v)
        if existing:
            existing.value = val_str
        else:
            session.add(SystemSetting(key=k, value=val_str))
        updated[k] = val_str
    if updated:
        session.add(
            AuditLog(
                user_id=user.id,
                action="settings_updated",
                entity_type="system_settings",
                details=f"Updated keys: {', '.join(sorted(updated.keys()))}",
            )
        )
        await session.commit()
    return await get_settings_api(session=session, user=user)
