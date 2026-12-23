"""Zone monitoring and dwell time service."""

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from app.core.logging import get_logger
from app.services.geometry import denormalize_point, polygon_contains, validate_polygon

logger = get_logger(__name__)


@dataclass
class ZoneState:
    """Per-track, per-zone presence state."""

    zone_id: str
    track_id: int
    inside: bool = False
    entered_at: Optional[float] = None
    grace_until: Optional[float] = None  # temporary loss grace period


@dataclass
class ZoneEvent:
    track_id: int
    zone_id: str
    zone_name: str
    zone_type: str
    event_type: str  # "zone_enter" or "zone_exit"
    timestamp: float
    duration_seconds: Optional[float] = None


class ZoneService:
    """Tracks zone entry/exit and dwell time per person."""

    def __init__(self, grace_seconds: float = 2.0):
        self.grace_seconds = grace_seconds
        self._lock = threading.Lock()
        self._states: Dict[Tuple[str, int], ZoneState] = {}
        # zone config cache: zone_id -> dict
        self._configs: Dict[str, dict] = {}

    def set_config(self, zone_id: str, config: dict) -> None:
        with self._lock:
            self._configs[zone_id] = config

    def remove_config(self, zone_id: str) -> None:
        with self._lock:
            self._configs.pop(zone_id, None)

    def update(
        self,
        zone_id: str,
        track_id: int,
        foot_point: Tuple[float, float],
        width: int,
        height: int,
        timestamp: Optional[float] = None,
    ) -> List[ZoneEvent]:
        ts = timestamp or time.time()
        key = (zone_id, track_id)
        events: List[ZoneEvent] = []

        config = self._configs.get(zone_id, {})
        polygon_norm = config.get("polygon", [])
        tolerance = config.get("boundary_tolerance", 0.01)
        zone_name = config.get("name", zone_id)
        zone_type = config.get("zone_type", "general")

        if not polygon_norm:
            return events

        polygon_px = [
            denormalize_point(x, y, width, height) for x, y in polygon_norm
        ]
        inside = polygon_contains(polygon_px, foot_point, tolerance)

        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = ZoneState(zone_id=zone_id, track_id=track_id)
                self._states[key] = state

            if inside:
                # back inside: cancel any pending exit grace
                state.grace_until = None
                if not state.inside:
                    state.inside = True
                    state.entered_at = ts
                    events.append(
                        ZoneEvent(
                            track_id=track_id,
                            zone_id=zone_id,
                            zone_name=zone_name,
                            zone_type=zone_type,
                            event_type="zone_enter",
                            timestamp=ts,
                        )
                    )
            else:
                if state.inside and state.grace_until is None:
                    # start grace period (temporary occlusion / detection loss)
                    state.grace_until = ts + self.grace_seconds
                if state.grace_until is not None and ts >= state.grace_until:
                    # grace expired: confirm exit
                    state.inside = False
                    state.grace_until = None
                    duration = None
                    if state.entered_at is not None:
                        duration = ts - state.entered_at
                    state.entered_at = None
                    events.append(
                        ZoneEvent(
                            track_id=track_id,
                            zone_id=zone_id,
                            zone_name=zone_name,
                            zone_type=zone_type,
                            event_type="zone_exit",
                            timestamp=ts,
                            duration_seconds=duration,
                        )
                    )

        return events

    def expire_track(self, zone_id: str, track_id: int) -> Optional[ZoneEvent]:
        """Called when a track expires; close the zone visit as incomplete."""
        key = (zone_id, track_id)
        with self._lock:
            state = self._states.get(key)
            if state is None or not state.inside:
                return None
            ts = time.time()
            state.inside = False
            duration = None
            if state.entered_at is not None:
                duration = ts - state.entered_at
            self._states.pop(key, None)
            config = self._configs.get(zone_id, {})
            return ZoneEvent(
                track_id=track_id,
                zone_id=zone_id,
                zone_name=config.get("name", zone_id),
                zone_type=config.get("zone_type", "general"),
                event_type="zone_exit",
                timestamp=ts,
                duration_seconds=duration,
            )

    def get_dwell(self, zone_id: str, track_id: int) -> Optional[float]:
        key = (zone_id, track_id)
        with self._lock:
            state = self._states.get(key)
            if state is None or not state.inside or state.entered_at is None:
                return None
            return time.time() - state.entered_at

    def get_zone_occupancy(self, zone_id: str) -> int:
        with self._lock:
            return sum(
                1 for (zid, _), st in self._states.items()
                if zid == zone_id and st.inside
            )

    def clear(self) -> None:
        with self._lock:
            self._states.clear()

    def validate_polygon(self, points: List[Tuple[float, float]]) -> Tuple[bool, str]:
        return validate_polygon(points)
