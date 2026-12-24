"""Pure OpenCV / math spatial precision & operational intelligence engines.

All modules run locally on CPU at near-zero latency (<2 ms typical):
  - HomographyCalibrator: 4-point floor homography -> 2D BEV minimap + real m/s & km/h speed
  - TailgateDetector: rapid double-crossing detection on counting lines
  - WrongWayDetector: one-way direction violation alerts
  - OpticalFlowPanicDetector: Farneback dense optical flow surge / panic variance
  - QueueMetricsTracker: queue order, abandonment count, and throughput (people/min)
  - CameraHealthDiagnostics: exposure, glare, low-light, blur, freeze + privacy zone suggestions
  - TrackGhostPredictor: extrapolated predicted path across brief occlusions
"""

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------- 1. Homography -> 2D Bird's-Eye View (BEV) & Real-World Speed ----------

class HomographyCalibrator:
    """Projects normalized foot points (0..1) into real-world floor coordinates (meters)."""

    def __init__(self):
        self.src_points_norm: List[Tuple[float, float]] = []  # 4 corners: TL, TR, BR, BL
        self.floor_width_m: float = 4.0
        self.floor_height_m: float = 6.0
        self.meter_per_pixel: Optional[float] = None
        self._H: Optional[np.ndarray] = None
        self._speed_history: Dict[int, Deque[Tuple[float, float, float]]] = {}  # tid -> (x_m, y_m, ts)

    @property
    def is_calibrated(self) -> bool:
        return self._H is not None

    def set_homography(
        self,
        points_norm: List[Tuple[float, float]],
        floor_width_m: float = 4.0,
        floor_height_m: float = 6.0,
    ) -> Tuple[bool, str]:
        if len(points_norm) != 4:
            return False, "Exactly 4 floor corner points are required."
        fw = max(0.5, min(200.0, float(floor_width_m)))
        fh = max(0.5, min(200.0, float(floor_height_m)))
        src = np.array([[float(x), float(y)] for x, y in points_norm], dtype=np.float32)
        if np.any(src < 0.0) or np.any(src > 1.0):
            return False, "Calibration points must be normalized between 0 and 1."
        area = float(cv2.contourArea(src))
        if area < 0.005:
            return False, "Selected floor quad is too small or collinear."
        dst = np.array([[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        if H is None or not np.all(np.isfinite(H)):
            return False, "Could not compute valid homography matrix."
        self.src_points_norm = [(float(x), float(y)) for x, y in src]
        self.floor_width_m = fw
        self.floor_height_m = fh
        self._H = H
        self._speed_history.clear()
        return True, f"Calibrated {fw:.1f}m × {fh:.1f}m floor plane"

    def set_meter_per_pixel(self, mpp: Optional[float]) -> None:
        if mpp is None or mpp <= 0:
            self.meter_per_pixel = None
        else:
            self.meter_per_pixel = max(0.0005, min(0.5, float(mpp)))

    def clear(self) -> None:
        self.src_points_norm = []
        self._H = None
        self.meter_per_pixel = None
        self._speed_history.clear()

    def to_world_meters(self, nx: float, ny: float) -> Optional[Tuple[float, float]]:
        if self._H is None:
            return None
        pt = np.array([[[float(nx), float(ny)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._H)
        wx, wy = float(out[0, 0, 0]), float(out[0, 0, 1])
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        # Clamp wild horizon extrapolations
        wx = max(-self.floor_width_m * 0.5, min(self.floor_width_m * 1.5, wx))
        wy = max(-self.floor_height_m * 0.5, min(self.floor_height_m * 1.5, wy))
        return (round(wx, 2), round(wy, 2))

    def to_bev_norm(self, nx: float, ny: float) -> Tuple[float, float]:
        """Return normalized (0..1, 0..1) coordinates for the 2D BEV radar minimap."""
        if self._H is not None:
            wm = self.to_world_meters(nx, ny)
            if wm is not None:
                return (
                    round(max(0.02, min(0.98, wm[0] / max(self.floor_width_m, 0.1))), 3),
                    round(max(0.02, min(0.98, wm[1] / max(self.floor_height_m, 0.1))), 3),
                )
        # Mild perspective fallback when uncalibrated (clearly flagged in UI as approximate)
        return (round(max(0.02, min(0.98, nx)), 3), round(max(0.02, min(0.98, ny)), 3))

    def update_speed_ms(
        self,
        track_id: int,
        nx: float,
        ny: float,
        px_speed: float,
        now: float,
    ) -> Tuple[Optional[float], Optional[float], str]:
        """Return (speed_mps, speed_kmh, source) for a track."""
        if self._H is not None:
            wm = self.to_world_meters(nx, ny)
            if wm is not None:
                hist = self._speed_history.setdefault(track_id, deque(maxlen=16))
                hist.append((wm[0], wm[1], now))
                # Measure displacement over ~0.8s window to avoid quantization jitter
                ref = None
                for rx, ry, rts in hist:
                    if (now - rts) >= 0.55:
                        ref = (rx, ry, rts)
                if ref is not None:
                    dt = max(now - ref[2], 0.1)
                    dist_m = math.hypot(wm[0] - ref[0], wm[1] - ref[1])
                    if dist_m < 0.12:
                        return (0.0, 0.0, "homography")
                    mps = min(12.0, dist_m / dt)
                    return (round(mps, 2), round(mps * 3.6, 1), "homography")
                return (0.0, 0.0, "homography")
        if self.meter_per_pixel is not None:
            mps = min(12.0, max(0.0, px_speed * self.meter_per_pixel))
            return (round(mps, 2), round(mps * 3.6, 1), "mpp")
        return (None, None, "uncalibrated")

    def to_dict(self) -> dict:
        return {
            "calibrated": self.is_calibrated,
            "points_norm": [[round(x, 4), round(y, 4)] for x, y in self.src_points_norm],
            "floor_width_m": self.floor_width_m,
            "floor_height_m": self.floor_height_m,
            "meter_per_pixel": self.meter_per_pixel,
        }


# ---------- 2. Tailgating Detection ----------

class TailgateDetector:
    """Flags when a 2nd distinct track crosses a line shortly after the 1st track."""

    def __init__(self, window_seconds: float = 1.5, cooldown_seconds: float = 4.0):
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._last_crossing: Dict[Tuple[str, str], Tuple[int, float]] = {}  # (line_id, dir) -> (tid, ts)
        self._last_alert: Dict[str, float] = {}
        self.events: Deque[dict] = deque(maxlen=25)

    def check(self, line_id: str, line_name: str, track_id: int, direction: str, now: float) -> Optional[dict]:
        key = (line_id, direction)
        prev = self._last_crossing.get(key)
        self._last_crossing[key] = (track_id, now)
        if prev is None:
            return None
        prev_tid, prev_ts = prev
        if prev_tid == track_id:
            return None
        gap = now - prev_ts
        if 0.05 <= gap <= self.window_seconds:
            if (now - self._last_alert.get(line_id, -99.0)) < self.cooldown_seconds:
                return None
            self._last_alert[line_id] = now
            ev = {
                "type": "tailgating",
                "line_id": line_id,
                "line_name": line_name,
                "lead_track_id": prev_tid,
                "follower_track_id": track_id,
                "direction": direction,
                "gap_seconds": round(gap, 2),
                "ts": now,
                "message": f"Tailgating on {line_name}: #{track_id} followed #{prev_tid} in {gap:.2f}s",
            }
            self.events.appendleft(ev)
            return ev
        return None


# ---------- 3. Wrong-Way / One-Way Direction Violation ----------

class WrongWayDetector:
    """Flags crossings violating a line's allowed direction ('both', 'entry_only', 'exit_only')."""

    def __init__(self, cooldown_seconds: float = 3.0):
        self.cooldown_seconds = cooldown_seconds
        self.rules: Dict[str, str] = {}  # line_id -> "both" | "entry_only" | "exit_only"
        self._last_alert: Dict[Tuple[str, int], float] = {}
        self.events: Deque[dict] = deque(maxlen=25)

    def set_rule(self, line_id: str, mode: str) -> None:
        if mode in {"both", "entry_only", "exit_only"}:
            self.rules[line_id] = mode

    def check(self, line_id: str, line_name: str, track_id: int, direction: str, now: float) -> Optional[dict]:
        mode = self.rules.get(line_id, "both")
        violation = (mode == "entry_only" and direction == "exit") or (mode == "exit_only" and direction == "entry")
        if not violation:
            return None
        key = (line_id, track_id)
        if (now - self._last_alert.get(key, -99.0)) < self.cooldown_seconds:
            return None
        self._last_alert[key] = now
        ev = {
            "type": "wrong_way",
            "line_id": line_id,
            "line_name": line_name,
            "track_id": track_id,
            "direction": direction,
            "rule": mode,
            "ts": now,
            "message": f"Wrong-way on {line_name}: #{track_id} moved {direction.upper()} ({mode.replace('_', ' ')})",
        }
        self.events.appendleft(ev)
        return ev


# ---------- 4. Optical Flow Panic / Crowd Surge Detection ----------

class OpticalFlowPanicDetector:
    """Uses Farneback dense optical flow to detect sudden running, surges, or chaotic scatter."""

    def __init__(self, check_interval: float = 0.25, surge_mag: float = 4.2, panic_var: float = 3.8):
        self.check_interval = check_interval
        self.surge_mag = surge_mag
        self.panic_var = panic_var
        self._prev_gray: Optional[np.ndarray] = None
        self._last_ts: float = -10.0
        self.avg_magnitude: float = 0.0
        self.peak_magnitude: float = 0.0
        self.direction_variance: float = 0.0
        self.state: str = "calm"  # calm | active | surge | panic
        self.vectors_norm: List[List[float]] = []  # sampled [x, y, dx, dy] for optional flow overlay

    def update(self, frame: np.ndarray, now: float) -> dict:
        if (now - self._last_ts) < self.check_interval:
            return self.to_dict()
        self._last_ts = now

        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return self.to_dict()

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=2, winsize=11,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        self._prev_gray = gray

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        active_mask = mag > 1.2
        self.avg_magnitude = round(float(mag.mean()), 2)
        self.peak_magnitude = round(float(np.percentile(mag, 98)), 2)

        active_count = int(active_mask.sum())
        if active_count > 120:
            angles = ang[active_mask]
            # Circular variance (0 = uniform marching, 1 = completely chaotic scatter)
            mean_cos = float(np.cos(angles).mean())
            mean_sin = float(np.sin(angles).mean())
            r = math.hypot(mean_cos, mean_sin)
            circ_var = max(0.0, min(1.0, 1.0 - r))
            self.direction_variance = round(circ_var * 5.0, 2)
        else:
            self.direction_variance = 0.0

        active_frac = active_count / float(mag.size)
        if active_frac > 0.22 and self.peak_magnitude >= self.surge_mag * 1.35 and self.direction_variance >= self.panic_var * 0.7:
            self.state = "panic"
        elif active_frac > 0.14 and self.peak_magnitude >= self.surge_mag:
            self.state = "surge"
        elif active_frac > 0.04:
            self.state = "active"
        else:
            self.state = "calm"

        # Sample sparse motion vectors for lightweight canvas rendering
        vecs: List[List[float]] = []
        sh, sw = gray.shape
        for gy in range(12, sh - 6, 15):
            for gx in range(12, sw - 6, 16):
                dx, dy = float(flow[gy, gx, 0]), float(flow[gy, gx, 1])
                m = math.hypot(dx, dy)
                if m > 1.8:
                    vecs.append([round(gx / sw, 3), round(gy / sh, 3), round(dx / sw, 4), round(dy / sh, 4)])
        self.vectors_norm = vecs[:48]
        return self.to_dict()

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "avg_magnitude": self.avg_magnitude,
            "peak_magnitude": self.peak_magnitude,
            "chaos_score": self.direction_variance,
            "vectors_norm": self.vectors_norm,
        }

    def reset(self) -> None:
        self._prev_gray = None
        self.state = "calm"
        self.vectors_norm = []


# ---------- 5. Smart Queue Service Metrics ----------

class QueueMetricsTracker:
    """Tracks queue position order, abandonment count, avg wait, and throughput (people/min)."""

    def __init__(self):
        self._member_enter: Dict[Tuple[str, int], float] = {}  # (zone_id, tid) -> enter_ts
        self._last_seen: Dict[Tuple[str, int], float] = {}
        self._served_ts: Deque[float] = deque(maxlen=120)
        self._wait_samples: Deque[float] = deque(maxlen=120)
        self.served_count: int = 0
        self.abandoned_count: int = 0
        self.positions: Dict[str, List[dict]] = {}  # zone_id -> ordered list

    def update(self, active_queue_members: Dict[str, List[int]], now: float) -> dict:
        current_keys = set()
        self.positions = {}
        for zid, tids in active_queue_members.items():
            for tid in tids:
                key = (zid, tid)
                current_keys.add(key)
                if key not in self._member_enter:
                    self._member_enter[key] = now
                self._last_seen[key] = now
            ordered = sorted(tids, key=lambda t: self._member_enter.get((zid, t), now))
            self.positions[zid] = [
                {"position": idx + 1, "track_id": tid, "wait_seconds": round(now - self._member_enter[(zid, tid)], 1)}
                for idx, tid in enumerate(ordered)
            ]

        for key in list(self._member_enter.keys()):
            if key not in current_keys and (now - self._last_seen.get(key, now)) > 2.5:
                wait = now - self._member_enter.pop(key)
                self._last_seen.pop(key, None)
                if wait >= 8.0:
                    self.abandoned_count += 1
        return self.to_dict(now)

    def mark_served(self, track_id: int, now: float) -> None:
        """Call when a track crosses any counting line right after standing in a queue."""
        matched = [k for k in self._member_enter.keys() if k[1] == track_id]
        if matched:
            for k in matched:
                wait = now - self._member_enter.pop(k)
                self._last_seen.pop(k, None)
                self._wait_samples.append(max(0.0, wait))
            self.served_count += 1
            self._served_ts.append(now)

    def to_dict(self, now: Optional[float] = None) -> dict:
        ts = now if now is not None else time.time()
        recent_5m = [t for t in self._served_ts if (ts - t) <= 300.0]
        throughput_ppm = round((len(recent_5m) / 5.0), 1)
        avg_wait = round(sum(self._wait_samples) / len(self._wait_samples), 1) if self._wait_samples else 0.0
        total_in_queue = sum(len(v) for v in self.positions.values())
        return {
            "in_queue": total_in_queue,
            "served_count": self.served_count,
            "abandoned_count": self.abandoned_count,
            "avg_wait_seconds": avg_wait,
            "throughput_per_min": throughput_ppm,
            "queues": self.positions,
        }


# ---------- 6. Camera Health Auto-Diagnostics & Privacy Zone Auto-Suggest ----------

class CameraHealthDiagnostics:
    """Real-time frame exposure/glare/focus/freeze quality check + reflective/screen auto-suggest."""

    def __init__(self, check_interval: float = 1.0):
        self.check_interval = check_interval
        self._last_ts = -10.0
        self._prev_small: Optional[np.ndarray] = None
        self._freeze_streak = 0
        self.last_result: dict = {
            "status": "unknown",
            "exposure": "ok",
            "brightness": 0.0,
            "focus_score": 0.0,
            "glare_percent": 0.0,
            "dark_percent": 0.0,
            "frozen": False,
            "issues": [],
        }

    def update(self, frame: np.ndarray, now: float) -> dict:
        if (now - self._last_ts) < self.check_interval:
            return self.last_result
        self._last_ts = now
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        brightness = float(gray.mean())
        focus_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        glare_pct = float((gray >= 248).mean() * 100.0)
        dark_pct = float((gray <= 16).mean() * 100.0)

        frozen = False
        if self._prev_small is not None:
            diff = float(cv2.absdiff(gray, self._prev_small).mean())
            if diff < 0.15:
                self._freeze_streak += 1
            else:
                self._freeze_streak = 0
            frozen = self._freeze_streak >= 4
        self._prev_small = gray

        issues: List[str] = []
        exposure = "ok"
        if brightness < 55.0 or dark_pct > 55.0:
            exposure = "low_light"
            issues.append("Low Light")
        elif brightness > 215.0 or glare_pct > 22.0:
            exposure = "glare"
            issues.append("High Glare")
        if focus_score < 28.0:
            issues.append("Soft Focus")
        if frozen:
            issues.append("Frame Frozen")

        status = "good" if not issues else ("critical" if (frozen or brightness < 20 or brightness > 242) else "warn")
        self.last_result = {
            "status": status,
            "exposure": exposure,
            "brightness": round(brightness, 1),
            "focus_score": round(focus_score, 1),
            "glare_percent": round(glare_pct, 1),
            "dark_percent": round(dark_pct, 1),
            "frozen": frozen,
            "issues": issues,
        }
        return self.last_result

    @staticmethod
    def suggest_privacy_zones(frame: np.ndarray) -> List[dict]:
        """Suggest candidate bright rectangular TV/monitor/window zones for optional privacy masking."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        suggestions: List[dict] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 900 or area > (320 * 180 * 0.35):
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(float(bh), 1.0)
            if len(approx) == 4 and 0.6 <= aspect <= 3.2:
                roi_mean = float(gray[y:y + bh, x:x + bw].mean())
                kind = "Bright Screen / Window" if roi_mean > 155 else "Monitor / Reflective Panel"
                suggestions.append({
                    "label": kind,
                    "brightness": round(roi_mean, 1),
                    "polygon": [
                        [round(x / 320.0, 4), round(y / 180.0, 4)],
                        [round((x + bw) / 320.0, 4), round(y / 180.0, 4)],
                        [round((x + bw) / 320.0, 4), round((y + bh) / 180.0, 4)],
                        [round(x / 320.0, 4), round((y + bh) / 180.0, 4)],
                    ],
                })
        suggestions.sort(key=lambda s: s["brightness"], reverse=True)
        return suggestions[:4]


# ---------- 7. Multi-Frame Track Re-Link ("Cross-Occlusion Ghost") ----------

@dataclass
class GhostPrediction:
    track_id: int
    start_px: Tuple[int, int]
    predicted_px: Tuple[int, int]
    age_seconds: float
    bbox_last: Tuple[float, float, float, float]


class TrackGhostPredictor:
    """Linear constant-velocity extrapolation for locked targets briefly occluded."""

    def __init__(self, max_ghost_seconds: float = 3.0):
        self.max_ghost_seconds = max_ghost_seconds
        self._last_state: Dict[int, dict] = {}

    def observe(self, track_id: int, center: Tuple[float, float], bbox: Tuple[float, float, float, float], now: float) -> None:
        st = self._last_state.get(track_id)
        if st is None:
            self._last_state[track_id] = {"center": center, "vel": (0.0, 0.0), "bbox": bbox, "ts": now}
            return
        dt = max(now - st["ts"], 0.03)
        vx = (center[0] - st["center"][0]) / dt
        vy = (center[1] - st["center"][1]) / dt
        # Clamp unrealistic jumps and smooth velocity
        vx = max(-350.0, min(350.0, 0.35 * vx + 0.65 * st["vel"][0]))
        vy = max(-350.0, min(350.0, 0.35 * vy + 0.65 * st["vel"][1]))
        st["center"] = center
        st["vel"] = (vx, vy)
        st["bbox"] = bbox
        st["ts"] = now

    def predict_missing(self, active_ids: set, tracked_ids: List[int], width: int, height: int, now: float) -> List[GhostPrediction]:
        out: List[GhostPrediction] = []
        watch = set(tracked_ids) if tracked_ids else set()
        for tid in list(self._last_state.keys()):
            st = self._last_state[tid]
            age = now - st["ts"]
            if age > 10.0:
                self._last_state.pop(tid, None)
                continue
            if tid in active_ids or (watch and tid not in watch):
                continue
            if 0.25 <= age <= self.max_ghost_seconds:
                vx, vy = st["vel"]
                px = int(max(4, min(width - 4, st["center"][0] + vx * min(age, 1.5))))
                py = int(max(4, min(height - 4, st["center"][1] + vy * min(age, 1.5))))
                sx, sy = int(st["center"][0]), int(st["center"][1])
                out.append(GhostPrediction(track_id=tid, start_px=(sx, sy), predicted_px=(px, py), age_seconds=round(age, 1), bbox_last=st["bbox"]))
        return out
