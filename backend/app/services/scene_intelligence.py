"""Zero-training scene intelligence helpers (pure OpenCV + pretrained COCO context).

Includes:
  - TamperDetector: lens cover, heavy blur, blackout/whiteout, camera shift
  - MotionGuard: MOG2 background-motion check to suppress static ghost objects
  - extract_clothing_color: anonymous HSV dominant torso color tag (no biometrics)
  - ObjectContextTracker: carried-item tags & unattended-bag detection
  - compute_proximity_pairs: pairwise crowd proximity warning lines
  - LoiterTracker: low-displacement loitering detection
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------- 1. Camera Tamper / Obstruction Detector ----------

@dataclass
class TamperStatus:
    tampered: bool = False
    reason: Optional[str] = None
    blur_score: float = 0.0
    brightness: float = 0.0
    diff_score: float = 0.0


class TamperDetector:
    """Detects blocked lens, blackout, whiteout, severe blur, or sudden camera bump."""

    def __init__(self, check_interval: float = 1.0):
        self.check_interval = check_interval
        self._last_check = 0.0
        self._ref_gray: Optional[np.ndarray] = None
        self._tamper_streak = 0
        self.status = TamperStatus()

    def update(self, frame: np.ndarray, now: Optional[float] = None) -> TamperStatus:
        ts = now if now is not None else time.time()
        if ts - self._last_check < self.check_interval:
            return self.status
        self._last_check = ts

        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        diff_score = 0.0
        if self._ref_gray is not None:
            diff_score = float(cv2.absdiff(gray, self._ref_gray.astype(np.uint8)).mean())
        # Slowly adapt reference background so lighting drift doesn't trigger false alerts
        if self._ref_gray is None:
            self._ref_gray = gray.astype(np.float32)
        else:
            cv2.accumulateWeighted(gray.astype(np.float32), self._ref_gray, 0.04)

        reason: Optional[str] = None
        if brightness < 12.0:
            reason = "Camera blackout / lens covered"
        elif brightness > 246.0:
            reason = "Camera whiteout / blinded"
        elif blur_score < 12.0:
            reason = "Camera defocused / obstructed"
        elif diff_score > 78.0:
            reason = "Sudden camera view shift / bump"

        if reason:
            self._tamper_streak += 1
        else:
            self._tamper_streak = 0

        self.status = TamperStatus(
            tampered=self._tamper_streak >= 2,
            reason=reason if self._tamper_streak >= 2 else None,
            blur_score=round(blur_score, 1),
            brightness=round(brightness, 1),
            diff_score=round(diff_score, 1),
        )
        return self.status

    def reset(self) -> None:
        self._ref_gray = None
        self._tamper_streak = 0
        self.status = TamperStatus()


# ---------- 2. OpenCV MOG2 Static-Object Motion Guard ----------

class MotionGuard:
    """Computes motion ratio, frame motion %, and cleaned motion regions via MOG2."""

    def __init__(self, history: int = 250, var_threshold: float = 34.0):
        self._sub = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False
        )
        self._mask: Optional[np.ndarray] = None
        self._scale = (320, 180)
        self._frame_count = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.motion_percent: float = 0.0
        self.regions_norm: List[Tuple[float, float, float, float]] = []

    def update(self, frame: np.ndarray) -> None:
        small = cv2.resize(frame, self._scale, interpolation=cv2.INTER_AREA)
        raw = self._sub.apply(small)
        cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self._kernel)
        cleaned = cv2.dilate(cleaned, self._kernel, iterations=2)
        self._mask = cleaned
        self._frame_count += 1
        if self._frame_count < 8:
            self.motion_percent = 0.0
            self.regions_norm = []
            return
        self.motion_percent = round(float((cleaned > 0).mean() * 100.0), 2)
        sw, sh = self._scale
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: List[Tuple[float, float, float, float]] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 160:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            regions.append((x / sw, y / sh, (x + w) / sw, (y + h) / sh))
        regions.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
        self.regions_norm = regions[:12]

    def motion_level(self) -> str:
        p = self.motion_percent
        if p < 1.0:
            return "calm"
        if p < 5.0:
            return "low"
        if p < 15.0:
            return "moderate"
        return "high"

    def is_ready(self) -> bool:
        return self._mask is not None and self._frame_count >= 15

    def motion_ratio(self, bbox: Tuple[float, float, float, float], width: int, height: int) -> float:
        if self._mask is None or width <= 0 or height <= 0:
            return 1.0
        sw, sh = self._scale
        x1 = max(0, min(sw - 1, int(bbox[0] * sw / width)))
        y1 = max(0, min(sh - 1, int(bbox[1] * sh / height)))
        x2 = max(x1 + 1, min(sw, int(bbox[2] * sw / width)))
        y2 = max(y1 + 1, min(sh, int(bbox[3] * sh / height)))
        roi = self._mask[y1:y2, x1:x2]
        if roi.size == 0:
            return 1.0
        return float((roi > 0).mean())

    def reset(self) -> None:
        self._sub = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=34.0, detectShadows=False
        )
        self._mask = None
        self._frame_count = 0
        self.motion_percent = 0.0
        self.regions_norm = []


# ---------- 3. Anonymous Torso Clothing Color Attribute (No Biometrics) ----------

def extract_clothing_color(
    frame: np.ndarray, bbox: Tuple[float, float, float, float]
) -> str:
    """Estimate dominant torso clothing color via HSV histogram (purely anonymous)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 24:
        return "unknown"
    # Sample inner torso region (avoids background edges and head/legs)
    tx1 = max(0, int(x1 + bw * 0.25))
    tx2 = min(w, int(x2 - bw * 0.25))
    ty1 = max(0, int(y1 + bh * 0.25))
    ty2 = min(h, int(y1 + bh * 0.65))
    if tx2 <= tx1 or ty2 <= ty1:
        return "unknown"
    roi = frame[ty1:ty2, tx1:tx2]
    if roi.size < 30:
        return "unknown"
    hsv = cv2.cvtColor(cv2.resize(roi, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    s_med = float(np.median(hsv[:, :, 1]))
    v_med = float(np.median(hsv[:, :, 2]))
    if v_med < 55:
        return "black"
    if s_med < 40:
        if v_med > 180:
            return "white"
        return "gray"
    hue = float(np.median(hsv[:, :, 0]))  # OpenCV hue: 0..179
    if hue < 10 or hue >= 165:
        return "red"
    if hue < 22:
        return "orange" if v_med > 130 else "brown"
    if hue < 34:
        return "yellow"
    if hue < 82:
        return "green"
    if hue < 130:
        return "blue"
    if hue < 152:
        return "purple"
    return "pink"


# ---------- 4. Pretrained Object Context: Carried Items & Unattended Bags ----------

COCO_ITEM_LABELS = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    63: "laptop",
}


class ObjectContextTracker:
    """Associates bags/items with nearby people and flags unattended bags."""

    def __init__(self, unattended_seconds: float = 45.0, owner_distance_norm: float = 0.16):
        self.unattended_seconds = unattended_seconds
        self.owner_distance_norm = owner_distance_norm
        # keyed by rounded grid cell -> {label, first_unattended, last_seen, bbox}
        self._bag_states: Dict[Tuple[str, int, int], dict] = {}

    def evaluate(
        self,
        items: List[Tuple[int, Tuple[float, float, float, float], float]],
        person_detections: list,
        width: int,
        height: int,
        now: float,
    ) -> Tuple[Dict[int, List[str]], List[dict]]:
        """Return (track_id -> [carried_labels], unattended_bag_alerts)."""
        carried: Dict[int, List[str]] = {}
        unattended: List[dict] = []
        seen_keys = set()

        for cls_id, bbox, conf in items:
            label = COCO_ITEM_LABELS.get(cls_id)
            if not label:
                continue
            bx = (bbox[0] + bbox[2]) / 2.0 / max(width, 1)
            by = (bbox[1] + bbox[3]) / 2.0 / max(height, 1)

            nearest_tid = None
            nearest_dist = 999.0
            for det in person_detections:
                px = (det.bbox[0] + det.bbox[2]) / 2.0 / max(width, 1)
                py = (det.bbox[1] + det.bbox[3]) / 2.0 / max(height, 1)
                dist = math.hypot(bx - px, by - py)
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_tid = det.track_id

            if nearest_tid is not None and nearest_dist <= self.owner_distance_norm:
                if label != "laptop":
                    carried.setdefault(nearest_tid, [])
                    if label not in carried[nearest_tid]:
                        carried[nearest_tid].append(label)
                continue

            if label not in {"backpack", "handbag", "suitcase"}:
                continue

            key = (label, int(bx * 10), int(by * 10))
            seen_keys.add(key)
            st = self._bag_states.get(key)
            if st is None:
                st = {"label": label, "first_unattended": now, "last_seen": now, "bbox": bbox, "conf": conf}
                self._bag_states[key] = st
            else:
                st["last_seen"] = now
                st["bbox"] = bbox
                st["conf"] = conf
            elapsed = now - st["first_unattended"]
            if elapsed >= self.unattended_seconds:
                unattended.append({
                    "label": label,
                    "bbox": bbox,
                    "confidence": round(conf, 2),
                    "duration_seconds": round(elapsed, 1),
                })

        for k in list(self._bag_states.keys()):
            if k not in seen_keys and (now - self._bag_states[k]["last_seen"]) > 5.0:
                self._bag_states.pop(k, None)

        return carried, unattended


# ---------- 5. Crowd Proximity & Loitering Helpers ----------

def compute_proximity_pairs(
    detections: list, width: int, height: int, threshold_norm: float = 0.085
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Return pairs of foot-points closer than normalized threshold distance."""
    pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    if len(detections) < 2 or width <= 0 or height <= 0:
        return pairs
    for i in range(len(detections)):
        fi = detections[i].foot_point
        nxi, nyi = fi[0] / width, fi[1] / height
        for j in range(i + 1, len(detections)):
            fj = detections[j].foot_point
            nxj, nyj = fj[0] / width, fj[1] / height
            if math.hypot(nxi - nxj, nyi - nyj) < threshold_norm:
                pairs.append(((int(fi[0]), int(fi[1])), (int(fj[0]), int(fj[1]))))
    return pairs


class LoiterTracker:
    """Flags tracks remaining inside a small radius longer than threshold seconds."""

    def __init__(self, loiter_seconds: float = 60.0, radius_norm: float = 0.06):
        self.loiter_seconds = loiter_seconds
        self.radius_norm = radius_norm
        self._anchors: Dict[int, Tuple[float, float, float]] = {}  # tid -> (nx, ny, since_ts)

    def update(
        self, track_id: int, foot_point: Tuple[float, float], width: int, height: int, now: float
    ) -> float:
        nx, ny = foot_point[0] / max(width, 1), foot_point[1] / max(height, 1)
        anchor = self._anchors.get(track_id)
        if anchor is None:
            self._anchors[track_id] = (nx, ny, now)
            return 0.0
        if math.hypot(nx - anchor[0], ny - anchor[1]) > self.radius_norm:
            self._anchors[track_id] = (nx, ny, now)
            return 0.0
        return now - anchor[2]

    def remove(self, track_id: int) -> None:
        self._anchors.pop(track_id, None)

    def clear(self) -> None:
        self._anchors.clear()
