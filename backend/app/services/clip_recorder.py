"""Bounded rolling event clip recorder (Frigate-style pre-buffer).

Stores lightweight JPEG frames in a fixed-size deque (~10 seconds, ~2-5 MB RAM).
Writes MP4 clips to disk ONLY on explicit user action or enabled alert rules,
respecting privacy defaults (continuous recording stays disabled).
"""

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BufferedFrame:
    ts: float
    jpeg: bytes


class ClipRecorder:
    """Per-camera bounded in-memory ring buffer that exports MP4 event clips on demand."""

    def __init__(self, max_seconds: float = 10.0, sample_interval: float = 0.18, jpeg_quality: int = 72):
        self.max_seconds = max_seconds
        self.sample_interval = max(0.0, sample_interval)
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        maxlen = int(max_seconds / self.sample_interval) + 5 if self.sample_interval > 0 else 150
        self._buffer: Deque[BufferedFrame] = deque(maxlen=max(10, maxlen))
        self._last_sample = 0.0

    def push_frame(self, frame: np.ndarray, ts: Optional[float] = None) -> None:
        now = ts if ts is not None else time.time()
        if now - self._last_sample < self.sample_interval:
            return
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        with self._lock:
            self._buffer.append(BufferedFrame(ts=now, jpeg=buf.tobytes()))
            cutoff = now - self.max_seconds
            while self._buffer and self._buffer[0].ts < cutoff:
                self._buffer.popleft()
        self._last_sample = now

    @staticmethod
    def clips_dir(camera_id: str) -> str:
        safe_id = "".join(c for c in camera_id if c.isalnum() or c in ("-", "_"))
        path = os.path.join(settings.exports_dir, "clips", safe_id)
        os.makedirs(path, exist_ok=True)
        return path

    def save_clip(self, camera_id: str, reason: str = "manual") -> Optional[dict]:
        """Encode the buffered frames into an MP4 file on disk."""
        with self._lock:
            items = list(self._buffer)
        if len(items) < 2:
            return None

        frames: List[Tuple[float, np.ndarray]] = []
        for it in items:
            arr = np.frombuffer(it.jpeg, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append((it.ts, img))
        if len(frames) < 2:
            return None

        duration = max(0.5, frames[-1][0] - frames[0][0])
        fps = max(2.0, min(20.0, len(frames) / duration))
        h, w = frames[0][1].shape[:2]

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_reason = "".join(c for c in reason if c.isalnum() or c in ("-", "_"))[:24] or "event"
        filename = f"clip_{stamp}_{safe_reason}.mp4"
        out_dir = self.clips_dir(camera_id)
        out_path = os.path.join(out_dir, filename)

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            for _, img in frames:
                if img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h))
                writer.write(img)
        finally:
            writer.release()

        # Auto-prune oldest clips so repeated Instant Replay clicks never fill disk!
        try:
            mp4s = sorted(
                (f for f in os.listdir(out_dir) if f.endswith(".mp4")),
                key=lambda n: os.path.getmtime(os.path.join(out_dir, n)),
                reverse=True,
            )
            for old_name in mp4s[25:]:
                os.remove(os.path.join(out_dir, old_name))
        except Exception:
            pass

        size_bytes = os.path.getsize(out_path) if os.path.exists(out_path) else 0
        logger.info("Saved %ss event clip for camera %s -> %s (%d bytes)", round(duration, 1), camera_id, filename, size_bytes)
        return {
            "filename": filename,
            "reason": reason,
            "duration_seconds": round(duration, 1),
            "frames": len(frames),
            "size_bytes": size_bytes,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def list_clips(self, camera_id: str) -> List[dict]:
        out_dir = self.clips_dir(camera_id)
        if not os.path.exists(out_dir):
            return []
        clips = []
        for name in sorted(os.listdir(out_dir), reverse=True):
            if not name.endswith(".mp4"):
                continue
            full = os.path.join(out_dir, name)
            st = os.stat(full)
            clips.append({
                "filename": name,
                "size_bytes": st.st_size,
                "created_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            })
        return clips[:30]

    def get_clip_path(self, camera_id: str, filename: str) -> Optional[str]:
        safe_name = os.path.basename(filename)
        if not safe_name.endswith(".mp4"):
            return None
        full = os.path.join(self.clips_dir(camera_id), safe_name)
        return full if os.path.exists(full) else None

    def delete_clip(self, camera_id: str, filename: str) -> bool:
        path = self.get_clip_path(camera_id, filename)
        if not path:
            return False
        os.remove(path)
        return True

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
