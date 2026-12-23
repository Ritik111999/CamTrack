"""Database models (SQLAlchemy 2.0 declarative base)."""

import enum
from datetime import datetime, timezone
from typing import List, Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _uuid() -> str:
    return str(uuid4())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserRole(str, enum.Enum):
    administrator = "administrator"
    operator = "operator"
    viewer = "viewer"


class CameraType(str, enum.Enum):
    webcam = "webcam"
    usb = "usb"
    ip = "ip"
    rtsp = "rtsp"
    http_mjpeg = "http_mjpeg"
    dvr_nvr = "dvr_nvr"
    file = "file"


class CameraStatus(str, enum.Enum):
    connecting = "connecting"
    online = "online"
    offline = "offline"
    reconnecting = "reconnecting"
    error = "error"
    stopped = "stopped"


class TrackStatus(str, enum.Enum):
    tentative = "tentative"
    active = "active"
    temporarily_lost = "temporarily_lost"
    expired = "expired"


class ZoneType(str, enum.Enum):
    general = "general"
    entry = "entry"
    exit = "exit"
    restricted = "restricted"
    waiting = "waiting"
    queue = "queue"
    staff_only = "staff_only"
    ignore = "ignore"


class CrossingDirection(str, enum.Enum):
    entry = "entry"
    exit = "exit"


class AlertSeverity(str, enum.Enum):
    info = "information"
    warning = "warning"
    critical = "critical"


class AlertStatus(str, enum.Enum):
    active = "active"
    acknowledged = "acknowledged"
    resolved = "resolved"


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default=UserRole.viewer.value)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    audit_logs: Mapped[List["AuditLog"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    camera_type: Mapped[str] = mapped_column(String(32), default=CameraType.webcam.value)
    device_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    stream_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    username: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # password_hash stores an encrypted/obscured credential; never returned in API responses
    password_hash: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    resolution: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    target_fps: Mapped[int] = mapped_column(Integer, default=15)
    detection_confidence: Mapped[float] = mapped_column(Float, default=0.35)
    model_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(32), default=CameraStatus.stopped.value)
    last_connected_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    sessions: Mapped[List["CameraSession"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )
    lines: Mapped[List["CountingLine"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )
    zones: Mapped[List["Zone"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )
    health_events: Mapped[List["CameraHealthEvent"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_cameras_status", "status"),
        Index("ix_cameras_enabled", "enabled"),
    )


class CameraSession(Base):
    __tablename__ = "camera_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    camera: Mapped["Camera"] = relationship(back_populates="sessions")
    tracks: Mapped[List["PersonTrack"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_camera_sessions_camera_active", "camera_id", "is_active"),
    )


class PhysicalArea(Base):
    __tablename__ = "physical_areas"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    initial_occupancy: Mapped[int] = mapped_column(Integer, default=0)
    max_capacity: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")
    operating_hours_start: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    operating_hours_end: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    adjustments: Mapped[List["OccupancyAdjustment"]] = relationship(
        back_populates="area", cascade="all, delete-orphan"
    )
    snapshots: Mapped[List["OccupancySnapshot"]] = relationship(
        back_populates="area", cascade="all, delete-orphan"
    )


class CountingLine(Base):
    __tablename__ = "counting_lines"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # normalized coordinates 0..1: [x1, y1, x2, y2]
    point_a_x: Mapped[float] = mapped_column(Float, nullable=False)
    point_a_y: Mapped[float] = mapped_column(Float, nullable=False)
    point_b_x: Mapped[float] = mapped_column(Float, nullable=False)
    point_b_y: Mapped[float] = mapped_column(Float, nullable=False)
    entry_side_label: Mapped[str] = mapped_column(String(64), default="Entry")
    exit_side_label: Mapped[str] = mapped_column(String(64), default="Exit")
    reversed: Mapped[bool] = mapped_column(Boolean, default=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    dead_zone: Mapped[float] = mapped_column(Float, default=0.02)
    stability_frames: Mapped[int] = mapped_column(Integer, default=3)
    crossing_sensitivity: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    camera: Mapped["Camera"] = relationship(back_populates="lines")
    events: Mapped[List["CrossingEvent"]] = relationship(
        back_populates="line", cascade="all, delete-orphan"
    )


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(32), default=ZoneType.general.value)
    color: Mapped[str] = mapped_column(String(16), default="#3B82F6")
    # normalized polygon: JSON text "[[x,y],...]"
    polygon: Mapped[str] = mapped_column(Text, nullable=False)
    max_occupancy: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    max_dwell_time_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    alert_threshold: Mapped[int] = mapped_column(Integer, default=1)
    alert_cooldown_seconds: Mapped[int] = mapped_column(Integer, default=60)
    boundary_tolerance: Mapped[float] = mapped_column(Float, default=0.01)
    active_schedule: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    camera: Mapped["Camera"] = relationship(back_populates="zones")
    visits: Mapped[List["ZoneVisit"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )


class PersonTrack(Base):
    __tablename__ = "person_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("camera_sessions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    track_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    # bounding box [x1, y1, x2, y2] in video pixels of last known frame
    bounding_box: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    foot_point_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    foot_point_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    visible_duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    current_zone: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    movement_direction: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default=TrackStatus.tentative.value)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    session: Mapped["CameraSession"] = relationship(back_populates="tracks")
    crossings: Mapped[List["CrossingEvent"]] = relationship(
        back_populates="track", cascade="all, delete-orphan"
    )
    zone_visits: Mapped[List["ZoneVisit"]] = relationship(
        back_populates="track", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_person_tracks_camera_session_track", "camera_id", "session_id", "track_id", unique=True),
        Index("ix_person_tracks_status", "status"),
    )


class CrossingEvent(Base):
    __tablename__ = "crossing_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    track_id_db: Mapped[str] = mapped_column(
        String(36), ForeignKey("person_tracks.id", ondelete="CASCADE"), index=True
    )
    line_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("counting_lines.id", ondelete="CASCADE"), index=True
    )
    camera_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    track_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    # idempotency key: camera+session+track+line+direction+rounded timestamp
    event_key: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    foot_point_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    foot_point_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    track: Mapped["PersonTrack"] = relationship(back_populates="crossings")
    line: Mapped["CountingLine"] = relationship(back_populates="events")


class ZoneVisit(Base):
    __tablename__ = "zone_visits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    track_id_db: Mapped[str] = mapped_column(
        String(36), ForeignKey("person_tracks.id", ondelete="CASCADE"), index=True
    )
    zone_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("zones.id", ondelete="CASCADE"), index=True
    )
    camera_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    track_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    zone_name: Mapped[str] = mapped_column(String(255), nullable=False)
    entered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    exited_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    exit_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    track: Mapped["PersonTrack"] = relationship(back_populates="zone_visits")
    zone: Mapped["Zone"] = relationship(back_populates="visits")

    __table_args__ = (
        Index("ix_zone_visits_camera_zone", "camera_id", "zone_id"),
    )


class OccupancyAdjustment(Base):
    __tablename__ = "occupancy_adjustments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    area_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("physical_areas.id", ondelete="CASCADE"), index=True
    )
    adjustment: Mapped[int] = mapped_column(Integer, nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    changed_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    area: Mapped["PhysicalArea"] = relationship(back_populates="adjustments")
    user: Mapped[Optional["User"]] = relationship()


class OccupancySnapshot(Base):
    __tablename__ = "occupancy_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    area_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("physical_areas.id", ondelete="CASCADE"), index=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, server_default=func.now()
    )
    visible_people: Mapped[int] = mapped_column(Integer, default=0)
    entries: Mapped[int] = mapped_column(Integer, default=0)
    exits: Mapped[int] = mapped_column(Integer, default=0)
    estimated_occupancy: Mapped[int] = mapped_column(Integer, default=0)

    area: Mapped["PhysicalArea"] = relationship(back_populates="snapshots")


class AlertRule(Base):
    __tablename__ = "alert_rules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    alert_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default=AlertSeverity.warning.value)
    camera_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    zone_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    area_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cooldown_seconds: Mapped[int] = mapped_column(Integer, default=60)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    webhook_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    rule_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("alert_rules.id", ondelete="SET NULL"), nullable=True
    )
    camera_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    zone_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    alert_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default=AlertSeverity.warning.value)
    status: Mapped[str] = mapped_column(
        String(16), default=AlertStatus.active.value, index=True
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    acknowledged_by: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    resolved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("ix_alerts_status_triggered", "status", "triggered_at"),
    )


class CameraHealthEvent(Base):
    __tablename__ = "camera_health_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    camera: Mapped["Camera"] = relationship(back_populates="health_events")


class HeatmapBucket(Base):
    __tablename__ = "heatmap_buckets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    camera_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    grid_x: Mapped[int] = mapped_column(Integer, nullable=False)
    grid_y: Mapped[int] = mapped_column(Integer, nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_heatmap_buckets_camera_grid", "camera_id", "grid_x", "grid_y", unique=True),
    )


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), onupdate=func.now()
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(128), nullable=False)
    entity_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    user: Mapped[Optional["User"]] = relationship(back_populates="audit_logs")


class VideoAnalysisJob(Base):
    __tablename__ = "video_analysis_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    original_filename: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default=JobStatus.queued.value)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    total_frames: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)
    entries: Mapped[int] = mapped_column(Integer, default=0)
    exits: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
