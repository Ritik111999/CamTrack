"""Pydantic schemas for API request/response validation."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator, validator


# ---------- Auth ----------

class UserBase(BaseModel):
    email: str
    role: str = "viewer"
    is_active: bool = True


class UserCreate(UserBase):
    password: str = Field(min_length=8)


class UserRead(UserBase):
    id: UUID
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Optional[UserRead] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class SetupRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=8, max_length=128)


# ---------- Camera ----------

class CameraBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    location: Optional[str] = None
    description: Optional[str] = None
    camera_type: str = "webcam"
    device_index: Optional[int] = None
    stream_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = Field(default=None, exclude=True)
    resolution: Optional[str] = None
    target_fps: int = Field(default=15, ge=1, le=60)
    detection_confidence: float = Field(default=0.35, ge=0.05, le=0.99)
    model_name: Optional[str] = None
    timezone: str = "Asia/Kolkata"
    enabled: bool = True


class CameraCreate(CameraBase):
    pass


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    camera_type: Optional[str] = None
    device_index: Optional[int] = None
    stream_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = Field(default=None, exclude=True)
    resolution: Optional[str] = None
    target_fps: Optional[int] = Field(default=None, ge=1, le=60)
    detection_confidence: Optional[float] = Field(default=None, ge=0.05, le=0.99)
    model_name: Optional[str] = None
    timezone: Optional[str] = None
    enabled: Optional[bool] = None


class CameraRead(BaseModel):
    id: UUID
    name: str
    location: Optional[str] = None
    description: Optional[str] = None
    camera_type: str = "webcam"
    device_index: Optional[int] = None
    stream_url: Optional[str] = None
    username: Optional[str] = None
    resolution: Optional[str] = None
    target_fps: int = 15
    detection_confidence: float = 0.35
    model_name: Optional[str] = None
    timezone: str = "Asia/Kolkata"
    enabled: bool = True
    status: str
    last_connected_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

    @validator("stream_url", pre=False, always=True)
    def _mask_url(cls, v):
        from app.core.security import mask_stream_url
        return mask_stream_url(v)


class CameraStatusRead(BaseModel):
    id: UUID
    name: str
    status: str
    enabled: bool
    visible_people: int = 0
    entries: int = 0
    exits: int = 0
    fps: float = 0.0
    inference_fps: float = 0.0
    inference_latency_ms: float = 0.0
    resolution: Optional[str] = None
    dropped_frames: int = 0
    reconnect_count: int = 0
    stale: bool = False
    last_connected_at: Optional[datetime] = None


class OverlayUpdate(BaseModel):
    show_boxes: Optional[bool] = None
    show_ids: Optional[bool] = None
    show_confidence: Optional[bool] = None
    show_trails: Optional[bool] = None
    show_dwell: Optional[bool] = None
    show_zones: Optional[bool] = None
    show_lines: Optional[bool] = None
    show_heatmap: Optional[bool] = None
    privacy_blur: Optional[bool] = None
    head_blur: Optional[bool] = None
    skeleton_only: Optional[bool] = None
    show_proximity: Optional[bool] = None
    show_objects: Optional[bool] = None
    show_motion: Optional[bool] = None
    show_status: Optional[bool] = None
    show_hands: Optional[bool] = None


# ---------- Tracking ----------

class TrackRead(BaseModel):
    id: UUID
    camera_id: UUID
    session_id: UUID
    track_id: int
    first_seen: datetime
    last_seen: datetime
    confidence: float
    bounding_box: Optional[List[float]] = None
    foot_point: Optional[List[float]] = None
    visible_duration_seconds: float
    current_zone: Optional[str] = None
    movement_direction: Optional[str] = None
    status: str

    model_config = ConfigDict(from_attributes=True)


# ---------- Counting Lines ----------

class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class CountingLineBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    point_a: Point
    point_b: Point
    entry_side_label: str = "Entry"
    exit_side_label: str = "Exit"
    reversed: bool = False
    enabled: bool = True
    dead_zone: float = Field(default=0.02, ge=0.0, le=0.5)
    stability_frames: int = Field(default=3, ge=1, le=30)
    crossing_sensitivity: float = Field(default=1.0, ge=0.0, le=5.0)


class CountingLineCreate(CountingLineBase):
    camera_id: Optional[UUID] = None


class CountingLineUpdate(BaseModel):
    name: Optional[str] = None
    point_a: Optional[Point] = None
    point_b: Optional[Point] = None
    entry_side_label: Optional[str] = None
    exit_side_label: Optional[str] = None
    reversed: Optional[bool] = None
    enabled: Optional[bool] = None
    dead_zone: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    stability_frames: Optional[int] = Field(default=None, ge=1, le=30)
    crossing_sensitivity: Optional[float] = Field(default=None, ge=0.0, le=5.0)


class CountingLineRead(CountingLineBase):
    id: UUID
    camera_id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _assemble_points(cls, data: Any):
        if hasattr(data, "point_a_x"):
            return {
                "id": data.id,
                "camera_id": data.camera_id,
                "name": data.name,
                "point_a": {"x": data.point_a_x, "y": data.point_a_y},
                "point_b": {"x": data.point_b_x, "y": data.point_b_y},
                "entry_side_label": data.entry_side_label,
                "exit_side_label": data.exit_side_label,
                "reversed": data.reversed,
                "enabled": data.enabled,
                "dead_zone": data.dead_zone,
                "stability_frames": data.stability_frames,
                "crossing_sensitivity": data.crossing_sensitivity,
                "created_at": data.created_at,
                "updated_at": data.updated_at,
            }
        return data


# ---------- Zones ----------

class ZoneBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    zone_type: str = "general"
    color: str = "#3B82F6"
    polygon: List[Point]
    max_occupancy: Optional[int] = Field(default=None, ge=0)
    max_dwell_time_seconds: Optional[int] = Field(default=None, ge=0)
    alert_threshold: int = Field(default=1, ge=0)
    alert_cooldown_seconds: int = Field(default=60, ge=0)
    boundary_tolerance: float = Field(default=0.01, ge=0.0, le=0.5)
    active_schedule: Optional[str] = None
    enabled: bool = True


class ZoneCreate(ZoneBase):
    camera_id: Optional[UUID] = None


class ZoneUpdate(BaseModel):
    name: Optional[str] = None
    zone_type: Optional[str] = None
    color: Optional[str] = None
    polygon: Optional[List[Point]] = None
    max_occupancy: Optional[int] = Field(default=None, ge=0)
    max_dwell_time_seconds: Optional[int] = Field(default=None, ge=0)
    alert_threshold: Optional[int] = Field(default=None, ge=0)
    alert_cooldown_seconds: Optional[int] = Field(default=None, ge=0)
    boundary_tolerance: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    active_schedule: Optional[str] = None
    enabled: Optional[bool] = None


class ZoneRead(ZoneBase):
    id: UUID
    camera_id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _parse_polygon(cls, data: Any):
        if hasattr(data, "polygon") and isinstance(data.polygon, str):
            try:
                raw = json.loads(data.polygon)
            except Exception:
                raw = []
            pts = [{"x": float(p[0]), "y": float(p[1])} for p in raw]
            return {
                "id": data.id,
                "camera_id": data.camera_id,
                "name": data.name,
                "zone_type": data.zone_type,
                "color": data.color,
                "polygon": pts,
                "max_occupancy": data.max_occupancy,
                "max_dwell_time_seconds": data.max_dwell_time_seconds,
                "alert_threshold": data.alert_threshold,
                "alert_cooldown_seconds": data.alert_cooldown_seconds,
                "boundary_tolerance": data.boundary_tolerance,
                "active_schedule": data.active_schedule,
                "enabled": data.enabled,
                "created_at": data.created_at,
                "updated_at": data.updated_at,
            }
        return data


# ---------- Areas ----------

class AreaBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None
    initial_occupancy: int = Field(default=0, ge=0)
    max_capacity: Optional[int] = Field(default=None, ge=0)
    timezone: str = "Asia/Kolkata"
    operating_hours_start: Optional[str] = None
    operating_hours_end: Optional[str] = None


class AreaCreate(AreaBase):
    pass


class AreaUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    initial_occupancy: Optional[int] = Field(default=None, ge=0)
    max_capacity: Optional[int] = Field(default=None, ge=0)
    timezone: Optional[str] = None
    operating_hours_start: Optional[str] = None
    operating_hours_end: Optional[str] = None


class AreaRead(AreaBase):
    id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class OccupancyAdjustmentCreate(BaseModel):
    adjustment: int
    reason: str = Field(min_length=1, max_length=255)


# ---------- Alerts ----------

class AlertBase(BaseModel):
    alert_type: str
    severity: str = "warning"
    message: str = Field(min_length=1)


class AlertRead(AlertBase):
    id: UUID
    rule_id: Optional[UUID] = None
    camera_id: Optional[UUID] = None
    zone_id: Optional[UUID] = None
    status: str
    triggered_at: datetime
    acknowledged_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class AlertRuleCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    alert_type: str
    severity: str = "warning"
    camera_id: Optional[str] = None
    zone_id: Optional[str] = None
    area_id: Optional[str] = None
    threshold: Optional[float] = None
    duration_seconds: Optional[int] = None
    cooldown_seconds: int = Field(default=60, ge=0)
    enabled: bool = True
    webhook_enabled: bool = False


class AlertRuleRead(AlertRuleCreate):
    id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)
