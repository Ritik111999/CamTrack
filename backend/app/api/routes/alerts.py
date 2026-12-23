"""Alerts and alert rules routes."""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.auth import get_current_user, require_role
from app.core.database import get_session
from app.core.security import utc_now
from app.models.database import Alert, AlertRule
from app.schemas.api import AlertRead, AlertRuleCreate, AlertRuleRead

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("/rules", response_model=List[AlertRuleRead])
async def list_rules(
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    result = await session.execute(select(AlertRule).order_by(AlertRule.created_at.desc()))
    return result.scalars().all()


@router.post("/rules", response_model=AlertRuleRead, status_code=201)
async def create_rule(
    data: AlertRuleCreate,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    rule = AlertRule(**data.model_dump())
    session.add(rule)
    await session.commit()
    await session.refresh(rule)
    return rule


@router.delete("/rules/{rule_id}", status_code=204)
async def delete_rule(
    rule_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator"])),
):
    rule = await session.get(AlertRule, rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail="Rule not found")
    await session.delete(rule)
    await session.commit()
    return None


@router.get("", response_model=List[AlertRead])
async def list_alerts(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    camera_id: Optional[str] = None,
    limit: int = 200,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    q = select(Alert).order_by(Alert.triggered_at.desc()).limit(min(limit, 500))
    if status:
        q = q.where(Alert.status == status)
    if severity:
        q = q.where(Alert.severity == severity)
    if camera_id:
        q = q.where(Alert.camera_id == camera_id)
    result = await session.execute(q)
    return result.scalars().all()


@router.get("/{alert_id}", response_model=AlertRead)
async def get_alert(
    alert_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(get_current_user),
):
    alert = await session.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert


@router.post("/{alert_id}/acknowledge", response_model=AlertRead)
async def acknowledge(
    alert_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    alert = await session.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.status = "acknowledged"
    alert.acknowledged_at = utc_now()
    alert.acknowledged_by = user.id
    await session.commit()
    await session.refresh(alert)
    return alert


@router.post("/{alert_id}/resolve", response_model=AlertRead)
async def resolve(
    alert_id: str,
    session: AsyncSession = Depends(get_session),
    user=Depends(require_role(["administrator", "operator"])),
):
    alert = await session.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.status = "resolved"
    alert.resolved_at = utc_now()
    await session.commit()
    await session.refresh(alert)
    return alert
