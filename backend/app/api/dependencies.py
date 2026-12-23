"""FastAPI dependencies (singletons)."""
from __future__ import annotations

from typing import Optional

from app.services.camera_manager import CameraManager
from app.services.streaming_service import StreamingService

_camera_manager: Optional[CameraManager] = None
_streaming_service: Optional[StreamingService] = None


def get_camera_manager() -> CameraManager:
    global _camera_manager
    if _camera_manager is None:
        _camera_manager = CameraManager()
    return _camera_manager


def get_streaming_service() -> StreamingService:
    global _streaming_service
    if _streaming_service is None:
        _streaming_service = StreamingService()
    return _streaming_service
