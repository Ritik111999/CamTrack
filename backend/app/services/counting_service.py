"""Bidirectional line crossing counting service."""

import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from app.core.logging import get_logger
from app.services.geometry import (
    denormalize_point,
    normalize_point,
    point_on_segment,
    segments_intersect,
    signed_distance_to_line,
)

logger = get_logger(__name__)


@dataclass
class LineState:
    """Per-track, per-line crossing state machine."""

    line_id: str
    track_id: int
    last_side: Optional[int] = None  # -1, 0, +1
    stable_side: Optional[int] = None
    stable_count: int = 0
    last_point_norm: Optional[Tuple[float, float]] = None
    stable_point_norm: Optional[Tuple[float, float]] = None
    last_timestamp: float = 0.0
    armed: bool = True  # can generate a new crossing


@dataclass
class CrossingResult:
    track_id: int
    line_id: str
    direction: Optional[str] = None  # "entry" or "exit"
    timestamp: float = 0.0
    foot_point: Optional[Tuple[float, float]] = None


class CountingService:
    """Detects bidirectional line crossings for tracks using normalized geometry."""

    def __init__(
        self,
        dead_zone: float = 0.02,
        stability_frames: int = 3,
        max_gap_seconds: float = 3.0,
        rearm_distance: float = 0.05,
    ):
        self.dead_zone = dead_zone
        self.stability_frames = stability_frames
        self.max_gap_seconds = max_gap_seconds
        self.rearm_distance = rearm_distance
        self._lock = threading.Lock()
        self._states: Dict[Tuple[str, int], LineState] = {}

    def _side(self, value: float, dead_zone: float) -> int:
        if value > dead_zone:
            return 1
        if value < -dead_zone:
            return -1
        return 0

    def update(
        self,
        line_id: str,
        track_id: int,
        foot_point: Tuple[float, float],
        p1_norm: Tuple[float, float],
        p2_norm: Tuple[float, float],
        width: int,
        height: int,
        reversed_direction: bool = False,
        timestamp: Optional[float] = None,
        dead_zone: Optional[float] = None,
        stability_frames: Optional[int] = None,
    ) -> CrossingResult:
        ts = timestamp if timestamp is not None else time.time()
        key = (line_id, track_id)
        dz = self.dead_zone if dead_zone is None else dead_zone
        req_stability = self.stability_frames if stability_frames is None else stability_frames

        foot_norm = normalize_point(foot_point[0], foot_point[1], width, height)
        dist_norm = signed_distance_to_line(foot_norm, p1_norm, p2_norm)
        current_side = self._side(dist_norm, dz)

        p1_px = denormalize_point(p1_norm[0], p1_norm[1], width, height)
        p2_px = denormalize_point(p2_norm[0], p2_norm[1], width, height)

        result = CrossingResult(
            track_id=track_id,
            line_id=line_id,
            timestamp=ts,
            foot_point=foot_point,
        )

        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = LineState(line_id=line_id, track_id=track_id, last_timestamp=ts)
                self._states[key] = state

            # If a prolonged tracking gap occurred, reset stable side so we do NOT
            # fabricate a crossing across unseen frames.
            gap = ts - state.last_timestamp if state.last_timestamp else 0.0
            state.last_timestamp = ts
            if gap > self.max_gap_seconds and state.stable_side is not None:
                state.stable_side = current_side if current_side != 0 else None
                state.last_side = current_side if current_side != 0 else None
                state.stable_count = 1 if current_side != 0 else 0
                state.stable_point_norm = foot_norm if current_side != 0 else None
                state.last_point_norm = foot_norm
                state.armed = True
                return result

            prev_point = state.stable_point_norm or state.last_point_norm
            state.last_point_norm = foot_norm

            # Person on the line or inside the dead zone: do not change stable side yet
            if current_side == 0:
                return result

            if state.stable_side is None:
                # First reliable observation: set initial side, never count as crossing
                state.stable_side = current_side
                state.last_side = current_side
                state.stable_point_norm = foot_norm
                state.stable_count = 1
                state.armed = True
                return result

            if current_side == state.stable_side:
                state.last_side = current_side
                state.stable_count += 1
                state.stable_point_norm = foot_norm
                # Re-arm once the person has moved well away from the line on their current side
                if not state.armed and abs(dist_norm) >= max(dz * 2.0, self.rearm_distance):
                    state.armed = True
                return result

            # Side changed: require consecutive stable observations
            if current_side != state.last_side:
                state.last_side = current_side
                state.stable_count = 1
                return result

            state.stable_count += 1
            if state.stable_count < req_stability:
                return result

            if not state.armed:
                return result

            # Verify the movement crosses the finite line segment (either the movement
            # segment intersects p1->p2, OR the current foot point projects onto p1->p2).
            crossed_segment = (
                prev_point is not None
                and segments_intersect(prev_point, foot_norm, p1_norm, p2_norm)
            )
            projects_on_segment = point_on_segment(foot_point, p1_px, p2_px)
            if not (crossed_segment and projects_on_segment):
                # Allow pure segment intersection when jumping fast at low FPS
                if not crossed_segment:
                    return result

            direction = "entry" if current_side == 1 else "exit"
            if reversed_direction:
                direction = "exit" if direction == "entry" else "entry"

            state.stable_side = current_side
            state.stable_point_norm = foot_norm
            state.armed = False  # suppress duplicates until moved away or re-armed
            result.direction = direction
            return result

    def rearm(self, line_id: str, track_id: int) -> None:
        """Allow a new crossing for this track/line once person moves away."""
        key = (line_id, track_id)
        with self._lock:
            state = self._states.get(key)
            if state is not None:
                state.armed = True

    def reset_track(self, line_id: str, track_id: int) -> None:
        key = (line_id, track_id)
        with self._lock:
            self._states.pop(key, None)

    def expire_missing(self, active_track_ids: set, now: float, expire_seconds: float = 30.0) -> None:
        with self._lock:
            to_remove = [
                k for k, st in self._states.items()
                if st.track_id not in active_track_ids and (now - st.last_timestamp) > expire_seconds
            ]
            for k in to_remove:
                self._states.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._states.clear()
