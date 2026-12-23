"""Deterministic geometry tests (no camera required)."""

import pytest

from app.services.geometry import (
    denormalize_point,
    moving_average,
    normalize_point,
    point_on_segment,
    polygon_contains,
    signed_distance_to_line,
    validate_polygon,
)


def test_signed_distance_direction():
    p1 = (0.0, 0.0)
    p2 = (10.0, 0.0)
    # point above the directed line (left side) => positive
    assert signed_distance_to_line((5.0, 1.0), p1, p2) > 0
    # point below => negative
    assert signed_distance_to_line((5.0, -1.0), p1, p2) < 0
    # on the line => ~0
    assert abs(signed_distance_to_line((5.0, 0.0), p1, p2)) < 1e-9


def test_point_on_segment():
    p1 = (0.0, 0.0)
    p2 = (10.0, 0.0)
    assert point_on_segment((5.0, 0.0), p1, p2) is True
    assert point_on_segment((11.0, 0.0), p1, p2) is False
    assert point_on_segment((-1.0, 0.0), p1, p2) is False


def test_normalize_denormalize_roundtrip():
    nx, ny = normalize_point(320, 240, 640, 480)
    assert nx == 0.5 and ny == 0.5
    px, py = denormalize_point(0.5, 0.5, 640, 480)
    assert px == 320.0 and py == 240.0


def test_polygon_contains():
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert polygon_contains(poly, (5.0, 5.0)) is True
    assert polygon_contains(poly, (15.0, 5.0)) is False


def test_polygon_validation():
    ok, msg = validate_polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    assert ok is True
    ok, msg = validate_polygon([(0.0, 0.0), (1.0, 1.0)])
    assert ok is False


def test_moving_average():
    pts = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
    sm = moving_average(pts, window=3)
    assert len(sm) == 3
    assert abs(sm[1][0] - 10.0) < 1e-6
