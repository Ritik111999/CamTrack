"""Deterministic zone and dwell tests."""

from app.services.dwell_service import DwellService
from app.services.zone_service import ZoneService


def test_zone_enter_exit():
    zs = ZoneService(grace_seconds=2.0)
    # normalized polygon for 100x100 image => 10x10 px square at top-left
    zs.set_config("z1", {"polygon": [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)],
                         "boundary_tolerance": 0.0, "name": "Reception", "zone_type": "general"})
    evs = zs.update("z1", 1, (5.0, 5.0), 100, 100, timestamp=100.0)
    assert len(evs) == 1 and evs[0].event_type == "zone_enter"
    evs = zs.update("z1", 1, (5.0, 5.0), 100, 100, timestamp=101.0)
    assert evs == []
    evs = zs.update("z1", 1, (50.0, 50.0), 100, 100, timestamp=104.0)  # leave, start grace
    assert evs == []
    evs = zs.update("z1", 1, (50.0, 50.0), 100, 100, timestamp=107.0)  # grace expired -> exit
    assert len(evs) == 1 and evs[0].event_type == "zone_exit"
    assert evs[0].duration_seconds == 7.0


def test_zone_grace_period_prevents_flicker():
    zs = ZoneService(grace_seconds=5.0)
    zs.set_config("z1", {"polygon": [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)],
                         "boundary_tolerance": 0.0, "name": "Reception", "zone_type": "general"})
    zs.update("z1", 1, (5.0, 5.0), 100, 100, timestamp=100.0)
    zs.update("z1", 1, (50.0, 5.0), 100, 100, timestamp=101.0)  # leave (starts grace)
    evs = zs.update("z1", 1, (5.0, 5.0), 100, 100, timestamp=102.0)  # return within grace
    assert evs == []


def test_dwell_record():
    ds = DwellService()
    ds.on_enter(1, "z1", "Reception", 100.0)
    assert ds.current_dwell(1, "z1") is not None
    rec = ds.on_exit(1, "z1", 130.0, duration_seconds=30.0, exit_reason="zone_exit")
    assert rec.completed is True
    assert rec.duration_seconds == 30.0


def test_occupancy_service():
    from app.services.occupancy_service import OccupancyService
    os_ = OccupancyService()
    os_.set_area("a1", initial_occupancy=5)
    os_.record_entry("a1", 3)
    os_.record_exit("a1", 1)
    assert os_.estimated("a1") == 7
    os_.adjust("a1", -2)
    assert os_.estimated("a1") == 5
    os_.set_area("a2", initial_occupancy=0)
    os_.record_exit("a2", 5)
    assert os_.estimated("a2") == 0
