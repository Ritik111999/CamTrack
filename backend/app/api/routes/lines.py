"""Counting lines routes mounted cleanly at /cameras/{id}/lines and /lines/{id}."""

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_camera_manager
from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.models.database import Camera, CountingLine
from app.schemas.api import CountingLineCreate, CountingLineRead, CountingLineUpdate
from app.services.camera_worker import LineConfig

router = APIRouter(tags=["counting-lines"])


async def _sync_worker_lines(session: AsyncSession, cm, camera_id: str) -> None:
    worker = cm.get_worker(camera_id)
    if not worker:
        return
    rows = (
        await session.execute(select(CountingLine).where(CountingLine.camera_id == camera_id))
    ).scalars().all()
    worker.set_lines([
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
        for l in rows
    ])


@router.get("/cameras/{camera_id}/lines", response_model=List[CountingLineRead])
async def list_lines(
    camera_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    result = await session.execute(
        select(CountingLine).where(CountingLine.camera_id == camera_id).order_by(CountingLine.created_at.asc())
    )
    return result.scalars().all()


@router.post("/cameras/{camera_id}/lines", response_model=CountingLineRead, status_code=201)
async def create_line(
    camera_id: str,
    data: CountingLineCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    cam = await session.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    line = CountingLine(
        camera_id=camera_id,
        name=data.name,
        point_a_x=data.point_a.x,
        point_a_y=data.point_a.y,
        point_b_x=data.point_b.x,
        point_b_y=data.point_b.y,
        entry_side_label=data.entry_side_label,
        exit_side_label=data.exit_side_label,
        reversed=data.reversed,
        enabled=data.enabled,
        dead_zone=data.dead_zone,
        stability_frames=data.stability_frames,
        crossing_sensitivity=data.crossing_sensitivity,
    )
    session.add(line)
    await session.commit()
    await session.refresh(line)
    await _sync_worker_lines(session, cm, camera_id)
    return line


@router.patch("/lines/{line_id}", response_model=CountingLineRead)
async def update_line(
    line_id: str,
    data: CountingLineUpdate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    line = await session.get(CountingLine, line_id)
    if not line:
        raise HTTPException(status_code=404, detail="Line not found")
    update = data.model_dump(exclude_unset=True)
    for k, v in update.items():
        if k == "point_a" and v is not None:
            line.point_a_x = v["x"]
            line.point_a_y = v["y"]
        elif k == "point_b" and v is not None:
            line.point_b_x = v["x"]
            line.point_b_y = v["y"]
        else:
            setattr(line, k, v)
    await session.commit()
    await session.refresh(line)
    await _sync_worker_lines(session, cm, str(line.camera_id))
    return line


@router.delete("/lines/{line_id}", status_code=204)
async def delete_line(
    line_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
    cm=Depends(get_camera_manager),
):
    line = await session.get(CountingLine, line_id)
    if not line:
        raise HTTPException(status_code=404, detail="Line not found")
    camera_id = str(line.camera_id)
    await session.delete(line)
    await session.commit()
    await _sync_worker_lines(session, cm, camera_id)
    return None
