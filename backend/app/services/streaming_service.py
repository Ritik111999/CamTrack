"""Replaceable video streaming service interface with MJPEG implementation."""

import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class StreamingService:
    """Produces MJPEG byte streams from per-camera annotated frame getters.

    Kept decoupled from inference so it can be replaced with WebRTC in the future.
    """

    def __init__(self, jpeg_quality: Optional[int] = None, target_fps: Optional[int] = None):
        self.jpeg_quality = jpeg_quality if jpeg_quality is not None else settings.jpeg_quality
        self.target_fps = target_fps if target_fps is not None else settings.stream_fps
        self._lock = threading.Lock()
        self._frame_getters: dict = {}  # camera_id -> callable returning np.ndarray or None

    def register(self, camera_id: str, getter: Callable[[], Optional[np.ndarray]]) -> None:
        with self._lock:
            self._frame_getters[camera_id] = getter

    def unregister(self, camera_id: str) -> None:
        with self._lock:
            self._frame_getters.pop(camera_id, None)

    def _encode(self, frame: Optional[np.ndarray]) -> Optional[bytes]:
        if frame is None:
            return None
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)]
        )
        if not ok:
            return None
        return buf.tobytes()

    def _placeholder_frame(self, text: str) -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (32, 23, 15)
        cv2.putText(
            img, text, (120, 185),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 195, 215), 2,
        )
        return img

    def mjpeg_generator(self, camera_id: str):
        """Yield MJPEG frames for a camera without blocking inference."""
        boundary = b"--frame"
        interval = 1.0 / max(1, self.target_fps)
        wait_count = 0

        while True:
            t0 = time.monotonic()
            with self._lock:
                getter = self._frame_getters.get(camera_id)
            if getter is None:
                data = self._encode(self._placeholder_frame("Stream stopped"))
                if data:
                    yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                break

            try:
                frame = getter()
            except Exception as exc:  # pragma: no cover
                logger.error("Frame getter error for %s: %s", camera_id, exc)
                frame = None

            if frame is None:
                wait_count += 1
                if wait_count == 1 or wait_count % 15 == 0:
                    data = self._encode(self._placeholder_frame("Connecting to camera..."))
                    if data:
                        yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                time.sleep(0.1)
                continue

            wait_count = 0
            data = self._encode(frame)
            if data is not None:
                yield (
                    boundary
                    + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(data)).encode("ascii")
                    + b"\r\n\r\n"
                    + data
                    + b"\r\n"
                )

            elapsed = time.monotonic() - t0
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
