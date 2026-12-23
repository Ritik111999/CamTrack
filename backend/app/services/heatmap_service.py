"""Movement heatmap service using a 2D accumulation grid."""

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

# Color map: blue -> green -> yellow -> red
HEATMAP_COLORS = [
    (0, 0, 255),     # blue low
    (0, 255, 0),     # green moderate
    (255, 255, 0),   # yellow high
    (255, 0, 0),     # red very high
]


@dataclass
class HeatmapConfig:
    grid_width: int = 40
    grid_height: int = 30
    decay_seconds: int = 300  # time-weight decay window


class HeatmapService:
    """Accumulates foot-point observations into a 2D grid with time-weighting."""

    def __init__(self, config: Optional[HeatmapConfig] = None):
        self.config = config or HeatmapConfig()
        self._lock = threading.Lock()
        # grid[x][y] = weight
        self._grid = np.zeros((self.config.grid_width, self.config.grid_height), dtype=np.float32)
        # observations: list of (x, y, timestamp, weight)
        self._observations: List[Tuple[float, float, float, float]] = []

    def add_point(
        self, x_norm: float, y_norm: float, timestamp: Optional[float] = None, weight: float = 1.0
    ) -> None:
        ts = timestamp or time.time()
        gx = int(min(max(x_norm * self.config.grid_width, 0), self.config.grid_width - 1))
        gy = int(min(max(y_norm * self.config.grid_height, 0), self.config.grid_height - 1))
        with self._lock:
            self._grid[gx, gy] += weight
            self._observations.append((x_norm, y_norm, ts, weight))
            # bound observations
            if len(self._observations) > 50000:
                self._observations = self._observations[-50000:]

    def decay(self, now: Optional[float] = None) -> None:
        ts = now or time.time()
        cutoff = ts - self.config.decay_seconds
        with self._lock:
            self._observations = [
                o for o in self._observations if o[2] > cutoff
            ]
            self._rebuild()

    def _rebuild(self) -> None:
        self._grid.fill(0.0)
        now = time.time()
        for x, y, ts, w in self._observations:
            age = now - ts
            if age < 0:
                age = 0
            time_weight = 1.0 / (1.0 + age)
            gx = int(min(max(x * self.config.grid_width, 0), self.config.grid_width - 1))
            gy = int(min(max(y * self.config.grid_height, 0), self.config.grid_height - 1))
            self._grid[gx, gy] += w * time_weight

    def get_grid(self) -> np.ndarray:
        with self._lock:
            return self._grid.copy()

    def get_grid_normalized(self) -> np.ndarray:
        grid = self.get_grid()
        max_val = float(grid.max())
        if max_val <= 0:
            return grid
        return grid / max_val

    def to_png(self, width: int = 640, height: int = 480) -> bytes:
        """Render heatmap as PNG bytes (color mapped, overlaid on dark background)."""
        import cv2

        grid = self.get_grid_normalized()
        # grid is [x, y]; transpose to image layout [y, x] before resizing
        img = cv2.resize(grid.T, (width, height), interpolation=cv2.INTER_LINEAR)
        img = (img * 255).astype(np.uint8)
        color_img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
        # dark background where no activity
        mask = img < 5
        color_img[mask] = (0, 0, 0)
        ok, buf = cv2.imencode(".png", color_img)
        if not ok:
            return b""
        return buf.tobytes()

    def reset(self) -> None:
        with self._lock:
            self._grid.fill(0.0)
            self._observations.clear()

    def clear(self) -> None:
        self.reset()
