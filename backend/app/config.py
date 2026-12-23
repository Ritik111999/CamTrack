"""Application configuration using pydantic-settings."""

from functools import lru_cache
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Application
    app_name: str = "VisionTrack AI"
    app_env: str = "development"
    debug: bool = True
    secret_key: str = Field(default="change-me-in-production-min-32-chars")
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    frontend_url: str = "http://localhost:5173"

    # Database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./storage/database/visiontrack.db"
    )

    # Security
    access_token_expire_minutes: int = 60
    algorithm: str = "HS256"
    bcrypt_rounds: int = 12
    allowed_origins: str = "http://localhost:5173"
    first_admin_email: str = "admin@visiontrack.local"
    first_admin_password: Optional[str] = None

    # CV Engine
    model_name: str = "yolo11n.pt"
    image_size: int = 800
    target_fps: int = 15
    confidence_threshold: float = 0.28
    iou_threshold: float = 0.5
    device: str = "auto"
    tracker: str = "visiontrack_bytetrack.yaml"
    max_concurrent_inference: int = 2

    # Camera / streaming
    stream_fps: int = 15
    jpeg_quality: int = 70
    max_frame_age_ms: int = 1000
    rtsp_allowed_networks: str = "192.168.0.0/16,10.0.0.0/8,127.0.0.0/8"

    # Analytics / occupancy
    default_timezone: str = "Asia/Kolkata"
    occupancy_cooldown_seconds: int = 30

    # Storage
    models_dir: str = "./storage/models"
    uploads_dir: str = "./storage/uploads"
    exports_dir: str = "./storage/exports"
    retention_days: int = 30

    # Alerts
    alert_webhook_enabled: bool = False
    alert_webhook_url: Optional[str] = None

    # Video analysis
    max_upload_mb: int = 2000
    max_video_duration_seconds: int = 7200

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"
        protected_namespaces = ()


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()


def get_allowed_origins() -> List[str]:
    return [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]


def get_rtsp_allowed_networks() -> List[str]:
    return [n.strip() for n in settings.rtsp_allowed_networks.split(",") if n.strip()]
