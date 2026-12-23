"""Occupancy management service."""

import threading
from dataclasses import dataclass
from typing import Dict, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AreaOccupancy:
    area_id: str
    initial_occupancy: int = 0
    entries: int = 0
    exits: int = 0
    manual_adjustments: int = 0
    visible_people: int = 0


class OccupancyService:
    """Computes estimated occupancy per physical area.

    Estimated Occupancy = Initial Occupancy + Entries - Exits + Manual Adjustments
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._areas: Dict[str, AreaOccupancy] = {}

    def set_area(
        self,
        area_id: str,
        initial_occupancy: int = 0,
        max_capacity: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._areas[area_id] = AreaOccupancy(
                area_id=area_id, initial_occupancy=initial_occupancy
            )

    def record_entry(self, area_id: str, count: int = 1) -> None:
        with self._lock:
            area = self._areas.setdefault(area_id, AreaOccupancy(area_id=area_id))
            area.entries += count

    def record_exit(self, area_id: str, count: int = 1) -> None:
        with self._lock:
            area = self._areas.setdefault(area_id, AreaOccupancy(area_id=area_id))
            area.exits += count

    def adjust(self, area_id: str, adjustment: int) -> None:
        with self._lock:
            area = self._areas.setdefault(area_id, AreaOccupancy(area_id=area_id))
            area.manual_adjustments += adjustment

    def set_visible(self, area_id: str, count: int) -> None:
        with self._lock:
            area = self._areas.setdefault(area_id, AreaOccupancy(area_id=area_id))
            area.visible_people = max(0, count)

    def get(self, area_id: str) -> Optional[AreaOccupancy]:
        with self._lock:
            return self._areas.get(area_id)

    def estimated(self, area_id: str) -> int:
        with self._lock:
            area = self._areas.get(area_id)
            if area is None:
                return 0
            est = (
                area.initial_occupancy
                + area.entries
                - area.exits
                + area.manual_adjustments
            )
            if est < 0:
                logger.warning(
                    "Occupancy negative for area %s: %d; clamping to 0", area_id, est
                )
                return 0
            return est

    def all_areas(self) -> Dict[str, AreaOccupancy]:
        with self._lock:
            return dict(self._areas)

    def reset_daily(self, area_id: str) -> None:
        """Reset entry/exit counters only, keep physical occupancy estimate."""
        with self._lock:
            area = self._areas.get(area_id)
            if area:
                area.entries = 0
                area.exits = 0

    def clear(self) -> None:
        with self._lock:
            self._areas.clear()
