"""Deterministic counting service tests."""

from app.services.counting_service import CountingService


def _svc(stability_frames=2):
    return CountingService(dead_zone=0.02, stability_frames=stability_frames)


# line p1=(0,0.5)->p2=(1,0.5) normalized => horizontal at y=50% of height.
# For a 100x100 image, side +1 = below line (y>50), side -1 = above line (y<50).
# direction == "entry" when ending on +1 side; "exit" when ending on -1 side.

def test_crossing_entry():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)   # side -1
    svc.update("L1", 1, (50.0, 80.0), p1, p2, w, h)   # side +1 count=1
    r = svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)  # side +1 count=2 -> entry
    assert r.direction == "entry"


def test_exit_direction():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)   # side +1
    svc.update("L1", 1, (50.0, 20.0), p1, p2, w, h)   # side -1 count=1
    r = svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)  # side -1 count=2 -> exit
    assert r.direction == "exit"


def test_duplicate_crossing_suppressed():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)
    svc.update("L1", 1, (50.0, 80.0), p1, p2, w, h)
    svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)  # entry (disarmed)
    assert svc.update("L1", 1, (50.0, 95.0), p1, p2, w, h).direction is None


def test_crossing_beyond_endpoint_not_counted():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (0.5, 0.5); w, h = 100, 100  # segment ends at x=50px
    svc.update("L1", 1, (20.0, 10.0), p1, p2, w, h)
    svc.update("L1", 1, (20.0, 90.0), p1, p2, w, h)
    r = svc.update("L1", 1, (90.0, 80.0), p1, p2, w, h)  # beyond endpoint
    assert r.direction is None


def test_standing_on_line_no_event():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    r = svc.update("L1", 1, (50.0, 50.0), p1, p2, w, h)
    assert r.direction is None


def test_rearm_allows_new_crossing():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)
    svc.update("L1", 1, (50.0, 80.0), p1, p2, w, h)
    svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)  # entry, disarmed
    svc.rearm("L1", 1)
    svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)  # to -1 count=1
    svc.update("L1", 1, (50.0, 5.0), p1, p2, w, h)   # to -1 count=2 -> exit
    svc.rearm("L1", 1)
    svc.update("L1", 1, (50.0, 80.0), p1, p2, w, h)  # to +1 count=1
    r = svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)  # to +1 count=2 -> entry
    assert r.direction == "entry"


def test_two_tracks_independent():
    svc = _svc()
    p1 = (0.0, 0.5); p2 = (1.0, 0.5); w, h = 100, 100
    svc.update("L1", 1, (50.0, 10.0), p1, p2, w, h)
    svc.update("L1", 1, (50.0, 80.0), p1, p2, w, h)
    r = svc.update("L1", 1, (50.0, 90.0), p1, p2, w, h)  # track1 entry
    assert r.direction == "entry"
    assert svc.update("L1", 2, (50.0, 10.0), p1, p2, w, h).direction is None
