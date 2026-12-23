"""Physical areas and occupancy management routes."""

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.models.database import AuditLog, CrossingEvent, OccupancyAdjustment, PhysicalArea
from app.schemas.api import AreaCreate, AreaRead, AreaUpdate, OccupancyAdjustmentCreate

router = APIRouter(prefix="/areas", tags=["areas"])


@router.get("", response_model=List[AreaRead])
async def list_areas(session: AsyncSession = Depends(get_session), user=Depends(get_current_user)):
    result = await session.execute(select(PhysicalArea).order_by(PhysicalArea.created_at.desc()))
    return result.scalars().all()


@router.post("", response_model=AreaRead, status_code=201)
async def create_area(
    data: AreaCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    area = PhysicalArea(**data.model_dump())
    session.add(area)
    await session.flush()
    session.add(
        AuditLog(
            user_id=user.id,
            action="area_created",
            entity_type="physical_area",
            entity_id=area.id,
            details=f"Area '{area.name}' created with initial_occupancy={area.initial_occupancy}",
        )
    )
    await session.commit()
    await session.refresh(area)
    return area


@router.patch("/{area_id}", response_model=AreaRead)
async def update_area(
    area_id: str,
    data: AreaUpdate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    area = await session.get(PhysicalArea, area_id)
    if not area:
        raise HTTPException(status_code=404, detail="Area not found")
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(area, k, v)
    session.add(
        AuditLog(
            user_id=user.id,
            action="area_updated",
            entity_type="physical_area",
            entity_id=area.id,
            details=f"Area '{area.name}' updated",
        )
    )
    await session.commit()
    await session.refresh(area)
    return area


@router.get("/{area_id}/occupancy")
async def area_occupancy(
    area_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    area = await session.get(PhysicalArea, area_id)
    if not area:
        raise HTTPException(status_code=404, detail="Area not found")
    entries = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "entry"))).scalar() or 0)
    exits = int((await session.execute(select(func.count(CrossingEvent.id)).where(CrossingEvent.direction == "exit"))).scalar() or 0)
    adj_sum = int((await session.execute(select(func.coalesce(func.sum(OccupancyAdjustment.adjustment), 0)).where(OccupancyAdjustment.area_id == area_id))).scalar() or 0)
    raw = area.initial_occupancy + entries - exits + adj_sum
    return {
        "area_id": area_id,
        "name": area.name,
        "initial_occupancy": area.initial_occupancy,
        "entries": entries,
        "exits": exits,
        "manual_adjustments": adj_sum,
        "estimated_occupancy": max(0, raw),
        "raw_estimate": raw,
        "anomaly": raw < 0,
        "max_capacity": area.max_capacity,
    }


@router.post("/{area_id}/adjustments")
async def add_adjustment(
    area_id: str,
    data: OccupancyAdjustmentCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    area = await session.get(PhysicalArea, area_id)
    if not area:
        raise HTTPException(status_code=404, detail="Area not found")
    adj = OccupancyAdjustment(
        area_id=area_id,
        adjustment=data.adjustment,
        reason=data.reason,
        changed_by_user_id=user.id,
    )
    session.add(adj)
    session.add(
        AuditLog(
            user_id=user.id,
            action="occupancy_adjusted",
            entity_type="physical_area",
            entity_id=area_id,
            details=f"Adjustment {data.adjustment:+d}: {data.reason}",
        )
    )
    await session.commit()
    await session.refresh(adj)
    return adj
