"""Analytics aggregation service (reads from in-memory tracking state + DB)."""

import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


class AnalyticsService:
    """Aggregates real-time analytics for the dashboard."""

    def __init__(self):
        self._lock = threading.Lock()
        # camera_id -> snapshot dict
        self._camera_snapshots: Dict[str, dict] = {}

    def update_camera_snapshot(self, camera_id: str, data: dict) -> None:
        with self._lock:
            self._camera_snapshots[camera_id] = {
                "timestamp": time.time(),
                **data,
            }

    def get_camera_snapshot(self, camera_id: str) -> Optional[dict]:
        with self._lock:
            snap = self._camera_snapshots.get(camera_id)
            if snap is None:
                return None
            return dict(snap)

    def all_snapshots(self) -> Dict[str, dict]:
        with self._lock:
            return dict(self._camera_snapshots)

    def summary(self) -> dict:
        with self._lock:
            snaps = list(self._camera_snapshots.values())
        visible = sum(s.get("visible_people", 0) for s in snaps)
        entries = sum(s.get("entries_today", 0) for s in snaps)
        exits = sum(s.get("exits_today", 0) for s in snaps)
        online = sum(1 for s in snaps if s.get("status") == "online")
        fps = sum(s.get("fps", 0) for s in snaps) / len(snaps) if snaps else 0
        return {
            "visible_people": visible,
            "today_entries": entries,
            "today_exits": exits,
            "estimated_occupancy": visible,
            "peak_occupancy": visible,
            "average_dwell_time_seconds": 0.0,
            "online_cameras": online,
            "total_cameras": len(snaps),
            "fps": round(fps, 2),
        }

    def clear(self) -> None:
        with self._lock:
            self._camera_snapshots.clear()
