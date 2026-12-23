"""Geometry helpers: line crossing, zones, coordinate conversion."""

from typing import List, Tuple

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import LinearRing

Point2D = Tuple[float, float]


def signed_distance_to_line(
    point: Point2D, p1: Point2D, p2: Point2D
) -> float:
    """Signed distance from point to infinite line through p1->p2.
    Positive means point is to the left of the directed line."""
    px, py = point
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    cross = dx * (py - y1) - dy * (px - x1)
    length = (dx * dx + dy * dy) ** 0.5
    if length == 0:
        return 0.0
    return cross / length


def point_on_segment(
    point: Point2D, p1: Point2D, p2: Point2D, tolerance: float = 0.0
) -> bool:
    """Check if point projects onto the finite segment p1-p2."""
    px, py = point
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return abs(px - x1) < 1e-6 and abs(py - y1) < 1e-6
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    return -tolerance <= t <= 1.0 + tolerance


def segments_intersect(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D) -> bool:
    """Check whether finite segments a1-a2 and b1-b2 intersect (including endpoints)."""
    def _orient(p: Point2D, q: Point2D, r: Point2D) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_seg(p: Point2D, q: Point2D, r: Point2D) -> bool:
        return (
            min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9
            and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9
        )

    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-9 and _on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-9 and _on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-9 and _on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-9 and _on_seg(b1, a2, b2):
        return True
    return False


def normalize_point(
    px: float, py: float, width: int, height: int
) -> Tuple[float, float]:
    """Convert video pixel coords to normalized 0..1."""
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    return px / width, py / height


def denormalize_point(
    nx: float, ny: float, width: int, height: int
) -> Tuple[float, float]:
    """Convert normalized 0..1 coords to video pixels."""
    return nx * width, ny * height


def polygon_contains(
    polygon_points: List[Tuple[float, float]], point: Point2D, tolerance: float = 0.0
) -> bool:
    """Point-in-polygon test with optional boundary tolerance (pixels)."""
    if len(polygon_points) < 3:
        return False
    poly = Polygon(polygon_points)
    pt = Point(point)
    if poly.contains(pt):
        return True
    if tolerance > 0:
        return poly.distance(pt) <= tolerance
    return False


def validate_polygon(points: List[Tuple[float, float]]) -> Tuple[bool, str]:
    """Validate a polygon: at least 3 points, non-self-intersecting, non-degenerate."""
    if len(points) < 3:
        return False, "Polygon needs at least 3 points"
    try:
        ring = LinearRing(points)
        if not ring.is_simple:
            return False, "Polygon self-intersects"
        poly = Polygon(points)
        if poly.area <= 1e-6:
            return False, "Polygon area is too small"
    except Exception as exc:  # pragma: no cover
        return False, f"Invalid polygon: {exc}"
    return True, "ok"


def moving_average(points: List[Point2D], window: int = 3) -> List[Point2D]:
    """Smooth a trajectory with a moving average."""
    if len(points) < window:
        return list(points)
    smoothed: List[Point2D] = []
    for i in range(len(points)):
        start = max(0, i - window // 2)
        end = min(len(points), i + window // 2 + 1)
        seg = points[start:end]
        sx = sum(p[0] for p in seg) / len(seg)
        sy = sum(p[1] for p in seg) / len(seg)
        smoothed.append((sx, sy))
    return smoothed
