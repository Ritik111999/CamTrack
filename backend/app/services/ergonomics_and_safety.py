"""Zero-training ergonomics, gaze, repetition counter, collapse timer, hand-zone reach & opt-in fatigue.

Privacy rules:
  - NO facial recognition, NO biometric templates, NO persistent face storage.
  - FatigueMonitor (MediaPipe Face Mesh EAR/MAR) is OFF by default and processes
    volatile numeric metrics strictly in RAM, immediately discarding images/landmarks.
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _angle_deg(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


# ---------- 1. Workspace Ergonomics & Posture Score (reuses yolov8s-pose!) ----------

def analyze_ergonomics(kps: List[Tuple[float, float, float]], bbox: Tuple[float, float, float, float]) -> Optional[dict]:
    """Compute shoulder-tilt angle, forward-head/slouch ratio, and 0-100 posture score."""
    if not kps or len(kps) < 7:
        return None
    nose, l_ear, r_ear, l_sh, r_sh = kps[0], kps[3], kps[4], kps[5], kps[6]
    if l_sh[2] < 0.40 or r_sh[2] < 0.40:
        return None
    sh_dx = r_sh[0] - l_sh[0]
    sh_dy = r_sh[1] - l_sh[1]
    sh_width = max(math.hypot(sh_dx, sh_dy), 12.0)
    # Tilt relative to horizontal (0 deg = level shoulders)
    raw_tilt = abs(math.degrees(math.atan2(sh_dy, sh_dx)))
    tilt_deg = min(raw_tilt, abs(180.0 - raw_tilt))

    sh_mid_x = (l_sh[0] + r_sh[0]) * 0.5
    sh_mid_y = (l_sh[1] + r_sh[1]) * 0.5

    # Forward-head / slouch ratio: vertical neck clearance normalized by shoulder width
    head_pts = [p for p in (nose, l_ear, r_ear) if p[2] > 0.35]
    if not head_pts:
        return None
    head_y = sum(p[1] for p in head_pts) / len(head_pts)
    neck_ratio = max(0.0, (sh_mid_y - head_y) / sh_width)  # typical upright >= 0.42

    score = 100.0
    if tilt_deg > 7.0:
        score -= min(30.0, (tilt_deg - 7.0) * 2.2)
    if neck_ratio < 0.40:
        score -= min(45.0, (0.40 - neck_ratio) * 145.0)
    # Slight penalty if torso leans strongly sideways
    head_x = sum(p[0] for p in head_pts) / len(head_pts)
    lean_ratio = abs(head_x - sh_mid_x) / sh_width
    if lean_ratio > 0.25:
        score -= min(25.0, (lean_ratio - 0.25) * 65.0)

    score_int = int(max(0, min(100, round(score))))
    if score_int >= 78:
        status = "Good Posture"
    elif tilt_deg > 14.0:
        status = "Shoulder Tilt"
    elif neck_ratio < 0.30:
        status = "Slouching"
    else:
        status = "Forward Lean"

    return {
        "score": score_int,
        "status": status,
        "shoulder_tilt_deg": round(tilt_deg, 1),
        "neck_ratio": round(neck_ratio, 2),
        "lean_ratio": round(lean_ratio, 2),
    }


# ---------- 2. Anonymous Head Orientation / Gaze Cone (NO face ID!) ----------

def estimate_gaze_direction(kps: List[Tuple[float, float, float]]) -> Optional[dict]:
    """Estimate facing direction (left/right/straight/down) from nose/eyes/ears keypoints."""
    if not kps or len(kps) < 7:
        return None
    nose, l_eye, r_eye, l_ear, r_ear, l_sh, r_sh = kps[0], kps[1], kps[2], kps[3], kps[4], kps[5], kps[6]
    if nose[2] < 0.40:
        return None
    ref_l = l_ear if l_ear[2] > 0.30 else (l_eye if l_eye[2] > 0.35 else None)
    ref_r = r_ear if r_ear[2] > 0.30 else (r_eye if r_eye[2] > 0.35 else None)
    if ref_l is None or ref_r is None:
        return None

    head_mid_x = (ref_l[0] + ref_r[0]) * 0.5
    head_mid_y = (ref_l[1] + ref_r[1]) * 0.5
    span = max(abs(ref_l[0] - ref_r[0]), 8.0)
    yaw = max(-1.0, min(1.0, (nose[0] - head_mid_x) / (span * 0.5)))  # -1=left, +1=right in image plane
    pitch = (nose[1] - head_mid_y) / span

    if abs(yaw) < 0.28 and pitch < 0.32:
        label = "Straight"
    elif pitch >= 0.36:
        label = "Down"
    elif yaw < -0.28:
        label = "Left"
    else:
        label = "Right"

    # Normalized cone vector for rendering
    vx = yaw * 1.1
    vy = max(-0.4, min(0.85, pitch * 1.2))
    norm = max(math.hypot(vx, vy), 0.25)
    return {
        "direction": label,
        "yaw": round(yaw, 2),
        "pitch": round(pitch, 2),
        "origin": (int(nose[0]), int(nose[1])),
        "vector": (round(vx / norm, 3), round(vy / norm, 3)),
    }


# ---------- 3. Joint-Angle Repetition Counter (Ultralytics workout pattern) ----------

class RepetitionCounter:
    """Counts cyclic joint repetitions (e.g. arm curl/wave, shoulder raise, squat)."""

    def __init__(self, mode: str = "arm_wave"):
        self.mode = mode  # "arm_wave" | "elbow_curl" | "squat"
        self._stage: Dict[int, str] = {}
        self.counts: Dict[int, int] = {}
        self.last_angles: Dict[int, float] = {}
        self.total_reps: int = 0

    def reset(self) -> None:
        self._stage.clear()
        self.counts.clear()
        self.last_angles.clear()
        self.total_reps = 0

    def update(self, track_id: int, kps: List[Tuple[float, float, float]]) -> Optional[dict]:
        if not kps or len(kps) < 17:
            return None
        angle = None
        up_thresh, down_thresh = 135.0, 65.0
        if self.mode == "arm_wave":
            # Shoulder angle (hip-shoulder-elbow) — picks more confident arm
            l_ok = kps[5][2] > 0.35 and kps[7][2] > 0.35 and kps[11][2] > 0.30
            r_ok = kps[6][2] > 0.35 and kps[8][2] > 0.35 and kps[12][2] > 0.30
            if l_ok:
                angle = _angle_deg((kps[11][0], kps[11][1]), (kps[5][0], kps[5][1]), (kps[7][0], kps[7][1]))
            elif r_ok:
                angle = _angle_deg((kps[12][0], kps[12][1]), (kps[6][0], kps[6][1]), (kps[8][0], kps[8][1]))
            up_thresh, down_thresh = 105.0, 48.0
        elif self.mode == "elbow_curl":
            l_ok = kps[5][2] > 0.35 and kps[7][2] > 0.35 and kps[9][2] > 0.35
            r_ok = kps[6][2] > 0.35 and kps[8][2] > 0.35 and kps[10][2] > 0.35
            if l_ok:
                angle = _angle_deg((kps[5][0], kps[5][1]), (kps[7][0], kps[7][1]), (kps[9][0], kps[9][1]))
            elif r_ok:
                angle = _angle_deg((kps[6][0], kps[6][1]), (kps[8][0], kps[8][1]), (kps[10][0], kps[10][1]))
            up_thresh, down_thresh = 148.0, 58.0
        else:  # squat
            l_ok = kps[11][2] > 0.35 and kps[13][2] > 0.35 and kps[15][2] > 0.35
            r_ok = kps[12][2] > 0.35 and kps[14][2] > 0.35 and kps[16][2] > 0.35
            if l_ok:
                angle = _angle_deg((kps[11][0], kps[11][1]), (kps[13][0], kps[13][1]), (kps[15][0], kps[15][1]))
            elif r_ok:
                angle = _angle_deg((kps[12][0], kps[12][1]), (kps[14][0], kps[14][1]), (kps[16][0], kps[16][1]))
            up_thresh, down_thresh = 160.0, 105.0

        if angle is None:
            return None
        self.last_angles[track_id] = round(angle, 1)
        prev = self._stage.get(track_id)
        if angle >= up_thresh:
            self._stage[track_id] = "open"
        elif angle <= down_thresh and prev == "open":
            self._stage[track_id] = "closed"
            self.counts[track_id] = self.counts.get(track_id, 0) + 1
            self.total_reps += 1
        return {"mode": self.mode, "angle_deg": round(angle, 1), "reps": self.counts.get(track_id, 0)}


# ---------- 4. Fall Recovery / Collapse Confirmation Timer ----------

class CollapseTimer:
    """Confirms true falls: rapid lying/horizontal posture followed by >5s immobility."""

    def __init__(self, confirm_seconds: float = 5.0):
        self.confirm_seconds = confirm_seconds
        self._down_since: Dict[int, float] = {}
        self._last_center: Dict[int, Tuple[float, float]] = {}

    def update(self, track_id: int, posture: str, center: Tuple[float, float], frame_h: int, now: float) -> dict:
        if posture != "lying":
            self._down_since.pop(track_id, None)
            self._last_center.pop(track_id, None)
            return {"state": "normal", "down_seconds": 0.0, "confirmed_fall": False}

        prev_c = self._last_center.get(track_id)
        self._last_center[track_id] = center
        if track_id not in self._down_since:
            self._down_since[track_id] = now
            return {"state": "monitoring", "down_seconds": 0.0, "confirmed_fall": False}

        # Reset if person is clearly moving/recovering
        if prev_c is not None and math.hypot(center[0] - prev_c[0], center[1] - prev_c[1]) > frame_h * 0.08:
            self._down_since[track_id] = now

        elapsed = now - self._down_since[track_id]
        confirmed = elapsed >= self.confirm_seconds
        return {
            "state": "confirmed_fall" if confirmed else "possible_fall",
            "down_seconds": round(elapsed, 1),
            "confirmed_fall": confirmed,
        }


# ---------- 5. Hand-to-Zone Reach & Touchless Air-Gesture Hold Controls ----------

class HandInteractionEngine:
    """Checks fingertips against restricted/shelf zones + hold-gesture triggers."""

    def __init__(self):
        self._hold_gesture: Optional[str] = None
        self._hold_since: float = 0.0
        self._triggered_at: Dict[str, float] = {}
        self.reach_alerts: Deque[dict] = deque(maxlen=15)

    def evaluate(
        self,
        hands: list,
        zones: list,
        width: int,
        height: int,
        now: float,
    ) -> Tuple[List[dict], Optional[dict]]:
        reaches: List[dict] = []
        target_types = {"restricted", "staff_only", "shelf", "queue"}
        for hand in hands:
            if not hand.landmarks or len(hand.landmarks) < 21:
                continue
            tips = [hand.landmarks[i] for i in (4, 8, 12, 16, 20)]
            for z in zones:
                if not z.enabled or z.zone_type not in target_types or len(z.polygon) < 3:
                    continue
                poly = np.array(z.polygon, dtype=np.float32)
                for px, py in tips:
                    nx, ny = px / max(width, 1), py / max(height, 1)
                    if cv2.pointPolygonTest(poly, (nx, ny), False) >= 0:
                        ev = {"zone_id": z.id, "zone_name": z.name, "zone_type": z.zone_type, "hand": hand.handedness, "ts": now}
                        reaches.append(ev)
                        if not self.reach_alerts or (now - self.reach_alerts[0]["ts"]) > 2.5:
                            self.reach_alerts.appendleft(ev)
                        break

        # Touchless air-gesture controls: Open Palm (3s) -> snapshot, Peace (2s) -> toggle focus
        trigger: Optional[dict] = None
        primary_g = hands[0].gesture if hands else None
        if primary_g in {"Open Palm", "Peace"}:
            if self._hold_gesture != primary_g:
                self._hold_gesture = primary_g
                self._hold_since = now
            else:
                held = now - self._hold_since
                need = 3.0 if primary_g == "Open Palm" else 2.0
                if held >= need and (now - self._triggered_at.get(primary_g, -99.0)) > 6.0:
                    self._triggered_at[primary_g] = now
                    action = "snapshot" if primary_g == "Open Palm" else "toggle_focus"
                    trigger = {"action": action, "gesture": primary_g, "held_seconds": round(held, 1), "ts": now}
        else:
            self._hold_gesture = None
            self._hold_since = 0.0
        return reaches, trigger


# ---------- 6. Opt-In Non-Biometric Fatigue Monitor (MediaPipe Face Mesh, RAM-only) ----------

# Eye & mouth landmark indices (standard MediaPipe Face Mesh topology)
_L_EYE = (33, 160, 158, 133, 153, 144)
_R_EYE = (362, 385, 387, 263, 373, 380)
_MOUTH = (61, 291, 13, 14)


def _ear(lm, idxs, w: int, h: int) -> float:
    pts = [(lm[i].x * w, lm[i].y * h) for i in idxs]
    v1 = math.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    v2 = math.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    hz = max(math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1]), 1e-4)
    return (v1 + v2) / (2.0 * hz)


class FatigueMonitor:
    """Opt-in ONLY (OFF by default). Computes volatile EAR/MAR/PERCLOS in RAM; zero biometrics saved."""

    def __init__(self, check_interval: float = 0.12):
        self.check_interval = check_interval
        self._mesh = None
        self._attempted = False
        self._last_ts = -10.0
        self._eye_closed_hist: Deque[Tuple[float, bool]] = deque(maxlen=250)
        self._blink_count = 0
        self._was_closed = False
        self._start_ts: Optional[float] = None
        self.last_metrics: dict = {
            "enabled": False,
            "face_detected": False,
            "ear": None,
            "mar": None,
            "perclos_pct": 0.0,
            "blinks_per_min": 0.0,
            "state": "off",
        }

    def _ensure_loaded(self):
        if self._mesh is not None or self._attempted:
            return self._mesh
        self._attempted = True
        try:
            import mediapipe as mp
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception:
            self._mesh = None
        return self._mesh

    def update(self, frame_bgr: np.ndarray, now: float) -> dict:
        if (now - self._last_ts) < self.check_interval:
            return self.last_metrics
        self._last_ts = now
        mesh = self._ensure_loaded()
        if mesh is None:
            self.last_metrics = {**self.last_metrics, "enabled": True, "state": "unavailable"}
            return self.last_metrics
        if self._start_ts is None:
            self._start_ts = now

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / max(w, 1))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = mesh.process(rgb)
        if not res.multi_face_landmarks:
            self.last_metrics = {**self.last_metrics, "enabled": True, "face_detected": False, "state": "no_face"}
            return self.last_metrics

        lm = res.multi_face_landmarks[0].landmark
        sh, sw = small.shape[:2]
        ear_val = (_ear(lm, _L_EYE, sw, sh) + _ear(lm, _R_EYE, sw, sh)) * 0.5
        mh = max(math.hypot((lm[_MOUTH[0]].x - lm[_MOUTH[1]].x) * sw, (lm[_MOUTH[0]].y - lm[_MOUTH[1]].y) * sh), 1e-4)
        mv = math.hypot((lm[_MOUTH[2]].x - lm[_MOUTH[3]].x) * sw, (lm[_MOUTH[2]].y - lm[_MOUTH[3]].y) * sh)
        mar_val = mv / mh

        closed = ear_val < 0.21
        if closed and not self._was_closed:
            self._blink_count += 1
        self._was_closed = closed
        self._eye_closed_hist.append((now, closed))
        while self._eye_closed_hist and (now - self._eye_closed_hist[0][0]) > 30.0:
            self._eye_closed_hist.popleft()
        perclos = (sum(1 for _, c in self._eye_closed_hist if c) / max(len(self._eye_closed_hist), 1)) * 100.0
        elapsed_min = max((now - self._start_ts) / 60.0, 0.25)
        bpm = self._blink_count / elapsed_min

        if perclos > 28.0:
            state = "drowsy"
        elif mar_val > 0.62:
            state = "yawning"
        else:
            state = "alert"

        self.last_metrics = {
            "enabled": True,
            "face_detected": True,
            "ear": round(ear_val, 3),
            "mar": round(mar_val, 3),
            "perclos_pct": round(perclos, 1),
            "blinks_per_min": round(bpm, 1),
            "state": state,
        }
        return self.last_metrics

    def close(self) -> None:
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:
                pass
            self._mesh = None
        self._eye_closed_hist.clear()
