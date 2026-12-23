"""Zones routes mounted cleanly at /cameras/{id}/zones and /zones/{id} (JSON safe)."""

import json
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.models.database import Camera, Zone
from app.schemas.api import ZoneCreate, ZoneRead, ZoneUpdate
from app.services.camera_worker import ZoneConfig
from app.services.geometry import validate_polygon

router = APIRouter(tags=["zones"])


async def _sync_worker_zones(session: AsyncSession, cm, camera_id: str) -> None:
    worker = cm.get_worker(camera_id)
    if not worker:
        return
    rows = (
        await session.execute(select(Zone).where(Zone.camera_id == camera_id))
    ).scalars().all()
    configs = []
    for z in rows:
        try:
            raw = json.loads(z.polygon)
            poly = [(float(a), float(b)) for a, b in raw]
        except Exception:
            continue
        configs.append(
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
    worker.set_zones(configs)


@router.get("/cameras/{camera_id}/zones", response_model=List[ZoneRead])
async def list_zones(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    result = await session.execute(
        select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.created_at.asc())
    )
    return result.scalars().all()


@router.post("/cameras/{camera_id}/zones", response_model=ZoneRead, status_code=201)
async def create_zone(
    camera_id: str,
    data: ZoneCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    polygon = [(p.x, p.y) for p in data.polygon]
    ok, msg = validate_polygon(polygon)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    zone = Zone(
        camera_id=camera_id,
        name=data.name,
        zone_type=data.zone_type,
        color=data.color,
        polygon=json.dumps([[round(p[0], 5), round(p[1], 5)] for p in polygon]),
        max_occupancy=data.max_occupancy,
        max_dwell_time_seconds=data.max_dwell_time_seconds,
        alert_threshold=data.alert_threshold,
        alert_cooldown_seconds=data.alert_cooldown_seconds,
        boundary_tolerance=data.boundary_tolerance,
        active_schedule=data.active_schedule,
        enabled=data.enabled,
    )
    session.add(zone)
    await session.commit()
    await session.refresh(zone)
    await _sync_worker_zones(session, cm, camera_id)
    return zone


@router.patch("/zones/{zone_id}", response_model=ZoneRead)
async def update_zone(
    zone_id: str,
    data: ZoneUpdate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    zone = await session.get(Zone, zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    update = data.model_dump(exclude_unset=True)
    if "polygon" in update and update["polygon"] is not None:
        polygon = [(p["x"], p["y"]) for p in update.pop("polygon")]
        ok, msg = validate_polygon(polygon)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        zone.polygon = json.dumps([[round(p[0], 5), round(p[1], 5)] for p in polygon])
    for k, v in update.items():
        setattr(zone, k, v)
    await session.commit()
    await session.refresh(zone)
    await _sync_worker_zones(session, cm, str(zone.camera_id))
    return zone


@router.delete("/zones/{zone_id}", status_code=204)
async def delete_zone(
    zone_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    zone = await session.get(Zone, zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    camera_id = str(zone.camera_id)
    await session.delete(zone)
    await session.commit()
    await _sync_worker_zones(session, cm, camera_id)
    return None
