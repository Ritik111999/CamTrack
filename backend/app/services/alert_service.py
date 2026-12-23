"""Rules-based alert engine."""

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Alert:
    id: str
    rule_id: Optional[str]
    camera_id: Optional[str]
    zone_id: Optional[str]
    alert_type: str
    severity: str
    status: str
    message: str
    triggered_at: float
    acknowledged_at: Optional[float] = None
    resolved_at: Optional[float] = None


@dataclass
class AlertRule:
    id: str
    name: str
    alert_type: str
    severity: str
    camera_id: Optional[str]
    zone_id: Optional[str]
    threshold: Optional[float]
    duration_seconds: Optional[float]
    cooldown_seconds: int
    enabled: bool


class AlertService:
    """Generates, acknowledges, and resolves alerts with cooldown suppression."""

    def __init__(self):
        self._lock = threading.Lock()
        self._alerts: Dict[str, Alert] = {}
        self._rules: Dict[str, AlertRule] = {}
        self._last_trigger: Dict[str, float] = {}  # rule_id -> timestamp
        self._active_conditions: Dict[str, float] = {}  # rule_id -> start time
        self._counter = 0

    def add_rule(self, rule: AlertRule) -> None:
        with self._lock:
            self._rules[rule.id] = rule

    def remove_rule(self, rule_id: str) -> None:
        with self._lock:
            self._rules.pop(rule_id, None)

    def _new_id(self) -> str:
        self._counter += 1
        return f"alert-{self._counter}"

    def create_alert(
        self,
        rule_id: Optional[str],
        camera_id: Optional[str],
        zone_id: Optional[str],
        alert_type: str,
        severity: str,
        message: str,
    ) -> Optional[Alert]:
        now = time.time()
        with self._lock:
            rule = self._rules.get(rule_id) if rule_id else None
            if rule and not rule.enabled:
                return None
            if rule:
                last = self._last_trigger.get(rule_id, 0)
                if now - last < rule.cooldown_seconds:
                    return None
                self._last_trigger[rule_id] = now
            alert = Alert(
                id=self._new_id(),
                rule_id=rule_id,
                camera_id=camera_id,
                zone_id=zone_id,
                alert_type=alert_type,
                severity=severity,
                status="active",
                message=message,
                triggered_at=now,
            )
            self._alerts[alert.id] = alert
            logger.info("Alert created: %s %s %s", alert_type, severity, message)
            return alert

    def resolve_alert(self, alert_id: str) -> Optional[Alert]:
        with self._lock:
            alert = self._alerts.get(alert_id)
            if alert is None or alert.status != "active":
                return None
            alert.status = "resolved"
            alert.resolved_at = time.time()
            logger.info("Alert resolved: %s", alert_id)
            return alert

    def acknowledge_alert(self, alert_id: str, user_id: Optional[str] = None) -> Optional[Alert]:
        with self._lock:
            alert = self._alerts.get(alert_id)
            if alert is None or alert.status != "active":
                return None
            alert.status = "acknowledged"
            alert.acknowledged_at = time.time()
            return alert

    def auto_resolve(self, alert_type: str, camera_id: Optional[str] = None) -> List[str]:
        resolved = []
        now = time.time()
        with self._lock:
            for alert in self._alerts.values():
                if (
                    alert.status == "active"
                    and alert.alert_type == alert_type
                    and (camera_id is None or alert.camera_id == camera_id)
                ):
                    alert.status = "resolved"
                    alert.resolved_at = now
                    resolved.append(alert.id)
        return resolved

    def get_active(self) -> List[Alert]:
        with self._lock:
            return [a for a in self._alerts.values() if a.status == "active"]

    def get_all(self) -> List[Alert]:
        with self._lock:
            return sorted(self._alerts.values(), key=lambda a: a.triggered_at, reverse=True)

    def clear(self) -> None:
        with self._lock:
            self._alerts.clear()
            self._last_trigger.clear()
            self._active_conditions.clear()
