"""Deterministic alert service tests."""

import time

from app.services.alert_service import Alert, AlertRule, AlertService


def _svc():
    return AlertService()


def test_alert_cooldown_suppression():
    svc = _svc()
    rule = AlertRule(id="r1", name="crowd", alert_type="crowd", severity="warning",
                     camera_id="c1", zone_id=None, threshold=10, duration_seconds=0,
                     cooldown_seconds=60, enabled=True)
    svc.add_rule(rule)
    a1 = svc.create_alert("r1", "c1", None, "crowd", "warning", "crowded")
    assert a1 is not None
    # immediately again: suppressed by cooldown
    a2 = svc.create_alert("r1", "c1", None, "crowd", "warning", "crowded")
    assert a2 is None
    # after cooldown passes
    rule.cooldown_seconds = 0
    svc.add_rule(rule)
    a3 = svc.create_alert("r1", "c1", None, "crowd", "warning", "crowded")
    assert a3 is not None


def test_alert_ack_and_resolve():
    svc = _svc()
    rule = AlertRule(id="r2", name="x", alert_type="camera_offline", severity="critical",
                     camera_id="c1", zone_id=None, threshold=None, duration_seconds=None,
                     cooldown_seconds=0, enabled=True)
    svc.add_rule(rule)
    a = svc.create_alert("r2", "c1", None, "camera_offline", "critical", "down")
    active = svc.get_active()
    assert len(active) == 1
    assert svc.acknowledge_alert(a.id).status == "acknowledged"
    assert svc.get_active() == []
    resolved = svc.resolve_alert(a.id)
    assert resolved is None  # already acked; our impl only resolves active
    # fresh alert resolve
    a2 = svc.create_alert("r2", "c1", None, "camera_offline", "critical", "down2")
    assert svc.resolve_alert(a2.id).status == "resolved"
