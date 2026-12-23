"""Dwell time tracking service."""

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DwellRecord:
    track_id: int
    zone_id: str
    zone_name: str
    entered_at: float
    exited_at: Optional[float] = None
    duration_seconds: Optional[float] = None
    completed: bool = False
    exit_reason: Optional[str] = None


class DwellService:
    """Aggregates dwell time records from zone events."""

    def __init__(self):
        self._lock = threading.Lock()
        self._records: Dict[Tuple[str, int], DwellRecord] = {}
        self._history: List[DwellRecord] = []

    def on_enter(
        self, track_id: int, zone_id: str, zone_name: str, timestamp: float
    ) -> None:
        key = (zone_id, track_id)
        with self._lock:
            self._records[key] = DwellRecord(
                track_id=track_id,
                zone_id=zone_id,
                zone_name=zone_name,
                entered_at=timestamp,
            )

    def on_exit(
        self,
        track_id: int,
        zone_id: str,
        timestamp: float,
        duration_seconds: Optional[float] = None,
        exit_reason: Optional[str] = None,
    ) -> Optional[DwellRecord]:
        key = (zone_id, track_id)
        with self._lock:
            rec = self._records.pop(key, None)
            if rec is None:
                return None
            rec.exited_at = timestamp
            rec.completed = True
            rec.exit_reason = exit_reason or "zone_exit"
            if duration_seconds is not None:
                rec.duration_seconds = duration_seconds
            elif rec.entered_at is not None:
                rec.duration_seconds = timestamp - rec.entered_at
            self._history.append(rec)
            return rec

    def on_expire(
        self, track_id: int, zone_id: str, timestamp: float
    ) -> Optional[DwellRecord]:
        return self.on_exit(
            track_id, zone_id, timestamp, exit_reason="tracking_expired"
        )

    def current_dwell(self, track_id: int, zone_id: str) -> Optional[float]:
        key = (zone_id, track_id)
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                return None
            return time.time() - rec.entered_at

    def history(self) -> List[DwellRecord]:
        with self._lock:
            return list(self._history)

    def zone_stats(self, zone_id: str) -> dict:
        with self._lock:
            durations = [
                r.duration_seconds
                for r in self._history
                if r.zone_id == zone_id and r.duration_seconds is not None
            ]
            current = [
                time.time() - r.entered_at
                for r in self._records.values()
                if r.zone_id == zone_id
            ]
        if not durations and not current:
            return {
                "zone_id": zone_id,
                "visits": 0,
                "average_dwell_seconds": 0.0,
                "max_dwell_seconds": 0.0,
                "current_visitors": 0,
            }
        all_d = durations + current
        return {
            "zone_id": zone_id,
            "visits": len(durations) + len(current),
            "average_dwell_seconds": sum(all_d) / len(all_d),
            "max_dwell_seconds": max(all_d),
            "current_visitors": len(current),
        }

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._history.clear()
