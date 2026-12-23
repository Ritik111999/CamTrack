"""Local real-time 21-landmark hand / palm / finger tracker using MediaPipe Hands.

Zero training, zero cloud APIs, zero biometrics. Lazy-initialized only when enabled.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

# Official MediaPipe 21-point hand skeleton topology
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Palm base & arches
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
]

_FINGER_TIPS = [4, 8, 12, 16, 20]


@dataclass
class HandResult:
    landmarks: List[Tuple[int, int]] = field(default_factory=list)  # 21 (x, y) pixel coords
    handedness: str = "Hand"
    fingers_up: int = 0
    raised_tips: List[int] = field(default_factory=list)  # subset of [4, 8, 12, 16, 20]
    gesture: str = "Hand"
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)


def _count_fingers(lm_norm: List[Tuple[float, float]], handedness: str) -> Tuple[int, List[int], str]:
    """Robust geometric finger extension detector (works for palm-facing & rotated hands)."""
    if len(lm_norm) < 21:
        return 0, [], "Hand"

    def dist(a: int, b: int) -> float:
        return float(np.hypot(lm_norm[a][0] - lm_norm[b][0], lm_norm[a][1] - lm_norm[b][1]))

    palm_scale = max(dist(0, 9), 1e-4)
    raised: List[int] = []

    # Thumb: compare tip(4) vs IP(3) distance to pinky MCP(17) — rotation-invariant!
    if dist(4, 17) > dist(3, 17) + palm_scale * 0.14 and dist(4, 5) > palm_scale * 0.34:
        raised.append(4)

    # Four fingers (index, middle, ring, pinky): tip farther from wrist(0) than PIP joint
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        if dist(tip, 0) > dist(pip, 0) + palm_scale * 0.12 and dist(tip, 0) > dist(mcp, 0) + palm_scale * 0.30:
            raised.append(tip)

    n = len(raised)
    if n == 5:
        gesture = "Open Palm"
    elif n == 0:
        gesture = "Fist"
    elif n == 2 and 8 in raised and 12 in raised:
        gesture = "Peace"
    elif n == 1 and 4 in raised:
        gesture = "Thumb"
    elif n == 1 and 8 in raised:
        gesture = "Point"
    else:
        gesture = f"{n} Fingers"
    return n, raised, gesture


class HandTracker:
    """Lazy wrapper around MediaPipe Hands (local XNNPACK CPU)."""

    def __init__(self, max_hands: int = 4, min_conf: float = 0.55):
        self.max_hands = max_hands
        self.min_conf = min_conf
        self._hands = None
        self._attempted = False
        self._cache: List[HandResult] = []
        self._cache_ts: float = -10.0

    def _ensure_loaded(self):
        if self._hands is not None or self._attempted:
            return self._hands
        self._attempted = True
        try:
            import mediapipe as mp

            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=0,  # Fastest accurate lite model for real-time webcam
                min_detection_confidence=self.min_conf,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe HandTracker loaded (max_hands=%d)", self.max_hands)
        except Exception as exc:
            logger.warning("HandTracker unavailable: %s", exc)
            self._hands = None
        return self._hands

    def detect(self, frame_bgr: np.ndarray, now: float, max_age: float = 0.08) -> List[HandResult]:
        if (now - self._cache_ts) < max_age:
            return self._cache
        hands = self._ensure_loaded()
        if hands is None:
            return []
        self._cache_ts = now
        h, w = frame_bgr.shape[:2]
        # Downscale cleanly for fast real-time detection (~8-12 ms on M4 CPU)
        scale = min(1.0, 640.0 / max(w, 1))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        out: List[HandResult] = []
        try:
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                labels = res.multi_handedness or []
                for idx, hlm in enumerate(res.multi_hand_landmarks):
                    handed = "Hand"
                    if idx < len(labels) and labels[idx].classification:
                        handed = labels[idx].classification[0].label
                    lm_norm = [(p.x, p.y) for p in hlm.landmark]
                    lm_px = [(int(p.x * w), int(p.y * h)) for p in hlm.landmark]
                    xs = [p[0] for p in lm_px]
                    ys = [p[1] for p in lm_px]
                    bbox = (max(0, min(xs) - 8), max(0, min(ys) - 8), min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8))
                    n_up, raised, gesture = _count_fingers(lm_norm, handed)
                    out.append(HandResult(
                        landmarks=lm_px,
                        handedness=handed,
                        fingers_up=n_up,
                        raised_tips=raised,
                        gesture=gesture,
                        bbox=bbox,
                    ))
        except Exception as exc:
            logger.debug("HandTracker process error: %s", exc)
        self._cache = out
        return out

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None


def draw_hands(out: np.ndarray, hands: List[HandResult]) -> None:
    """Render surgical 21-point hand skeletons matching VisionTrack Obsidian/Teal/Amber UI."""
    if not hands:
        return
    h, w = out.shape[:2]
    teal = (166, 184, 20)     # #14B8A6 BGR
    teal_hi = (191, 212, 45)  # #2DD4BF BGR
    amber = (11, 158, 245)    # #F59E0B BGR
    dark_rim = (24, 20, 20)   # #141418 BGR
    bright = (245, 244, 244)  # #F4F4F5 BGR

    for hand in hands:
        lm = hand.landmarks
        if len(lm) < 21:
            continue
        # Subtle translucent palm polygon fill
        palm_pts = np.array([lm[0], lm[1], lm[5], lm[9], lm[13], lm[17]], dtype=np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [palm_pts], teal)
        cv2.addWeighted(layer, 0.16, out, 0.84, 0, out)

        # Crisp dark-rimmed finger/palm bones
        for i, j in HAND_CONNECTIONS:
            cv2.line(out, lm[i], lm[j], dark_rim, 3, cv2.LINE_AA)
        for i, j in HAND_CONNECTIONS:
            cv2.line(out, lm[i], lm[j], teal_hi, 1, cv2.LINE_AA)

        # Joint nodes + Signal Amber highlights on raised fingertips
        raised_set = set(hand.raised_tips)
        for idx, pt in enumerate(lm):
            if idx in raised_set:
                cv2.circle(out, pt, 5, dark_rim, -1, cv2.LINE_AA)
                cv2.circle(out, pt, 4, amber, -1, cv2.LINE_AA)
                cv2.circle(out, pt, 1, bright, -1, cv2.LINE_AA)
            elif idx in _FINGER_TIPS:
                cv2.circle(out, pt, 3, dark_rim, -1, cv2.LINE_AA)
                cv2.circle(out, pt, 2, bright, -1, cv2.LINE_AA)
            else:
                cv2.circle(out, pt, 3, dark_rim, -1, cv2.LINE_AA)
                cv2.circle(out, pt, 2, teal, -1, cv2.LINE_AA)

        # Compact #141418 gesture / finger count badge above hand
        bx1, by1, _, _ = hand.bbox
        label = f"{hand.gesture} | {hand.fingers_up}/5"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        px1 = max(2, min(w - tw - 20, bx1))
        py1 = max(4, by1 - th - 16)
        px2, py2 = px1 + tw + 18, py1 + th + 10
        b_layer = out.copy()
        cv2.rectangle(b_layer, (px1, py1), (px2, py2), dark_rim, -1)
        cv2.addWeighted(b_layer, 0.86, out, 0.14, 0, out)
        cv2.rectangle(out, (px1, py1 + 2), (px1 + 3, py2 - 2), amber if hand.fingers_up == 5 else teal, -1)
        cv2.putText(out, label, (px1 + 9, py1 + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, bright, 1, cv2.LINE_AA)
