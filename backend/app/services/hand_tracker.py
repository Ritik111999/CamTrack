"""Local real-time 21-landmark hand / palm / finger tracker using MediaPipe Hands.

Zero training, zero cloud APIs, zero biometrics. Lazy-initialized only when enabled.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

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
    score: float = 1.0


def _joint_angle_deg(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Interior angle (degrees) at vertex b between vectors (a - b) and (c - b)."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = float(np.hypot(v1x, v1y))
    n2 = float(np.hypot(v2x, v2y))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return float(np.degrees(np.arccos(cos_a)))


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _deduplicate_hands(candidates: List[Tuple[HandResult, Tuple[float, float], float]]) -> List[Tuple[HandResult, Tuple[float, float], float]]:
    """Suppress duplicate overlapping MediaPipe detections on the same physical hand.

    Each tuple is (HandResult, palm_center_px, palm_scale_px).
    """
    ordered = sorted(
        candidates,
        key=lambda item: (item[0].score, (item[0].bbox[2] - item[0].bbox[0]) * (item[0].bbox[3] - item[0].bbox[1])),
        reverse=True,
    )
    kept: List[Tuple[HandResult, Tuple[float, float], float]] = []
    for cand in ordered:
        c_res, c_palm, c_ps = cand
        duplicate = False
        for k_res, k_palm, k_ps in kept:
            if _bbox_iou(c_res.bbox, k_res.bbox) >= 0.35:
                duplicate = True
                break
            dist_p = float(np.hypot(c_palm[0] - k_palm[0], c_palm[1] - k_palm[1]))
            if dist_p < max(c_ps, k_ps, 20.0) * 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _count_fingers(
    lm_norm: List[Tuple[float, float]], handedness: str, aspect: float = 1.0
) -> Tuple[int, List[int], str]:
    """Robust isotropic finger extension detector using distance ratios + joint angles.

    Pass `aspect = frame_width / frame_height` when using normalized [0..1] MediaPipe
    landmarks so 16:9 webcams do NOT compress horizontal thumb distances by 1.78x!
    """
    if len(lm_norm) < 21:
        return 0, [], "Hand"

    # Convert to isotropic coordinate space (preserves true angles & distances on 16:9/4:3/portrait)
    pts = [(x * aspect, y) for x, y in lm_norm] if aspect != 1.0 else lm_norm

    def dist(a: int, b: int) -> float:
        return float(np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]))

    palm_scale = max(dist(0, 9), 1e-4)
    raised: List[int] = []

    # Thumb: rotation-invariant distance from pinky MCP (17) + clearance from index/middle MCP
    # + straightness angle at IP joint (2-3-4). Catches BOTH upright open-palm thumbs
    # AND wide-splayed thumbs, while rejecting fists & peace signs where the thumb curls across the palm.
    thumb_diff_17 = (dist(4, 17) - dist(3, 17)) / palm_scale
    thumb_to_idx = dist(4, 5) / palm_scale
    thumb_to_mid = dist(4, 9) / palm_scale
    thumb_ip_ang = _joint_angle_deg(pts[2], pts[3], pts[4])
    thumb_extended = (
        (thumb_diff_17 > 0.055 and thumb_to_idx > 0.30 and thumb_to_mid > 0.45 and thumb_ip_ang >= 135.0)
        or (thumb_diff_17 > 0.04 and thumb_to_idx > 0.50 and thumb_ip_ang >= 120.0)
    )
    if thumb_extended:
        raised.append(4)

    # Four fingers (index, middle, ring, pinky): radial distance from wrist + MCP->PIP->TIP straightness
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        diff_w = (dist(tip, 0) - dist(pip, 0)) / palm_scale
        diff_m = (dist(tip, 0) - dist(mcp, 0)) / palm_scale
        ang = _joint_angle_deg(pts[mcp], pts[pip], pts[tip])
        if diff_w > 0.08 and diff_m > 0.25 and ang >= 125.0:
            raised.append(tip)

    n = len(raised)
    if n == 5:
        gesture = "Open Palm"
    elif n == 0:
        gesture = "Fist"
    elif n == 3 and 12 in raised and 16 in raised and 20 in raised and dist(4, 8) < palm_scale * 0.30:
        gesture = "OK"
    elif n == 2 and 8 in raised and 12 in raised:
        gesture = "Peace"
    elif n == 2 and 8 in raised and 20 in raised:
        gesture = "Rock"
    elif n == 1 and 4 in raised:
        gesture = "Thumb"
    elif n == 1 and 8 in raised:
        gesture = "Point"
    else:
        gesture = f"{n} Fingers"
    return n, raised, gesture


class HandTracker:
    """Lazy wrapper around full-accuracy MediaPipe Hands (local XNNPACK CPU)."""

    def __init__(self, max_hands: int = 4, min_conf: float = 0.50, model_complexity: int = 1):
        self.max_hands = max_hands
        self.min_conf = min_conf
        self.model_complexity = model_complexity
        self._hands = None
        self._attempted = False
        self._cache: List[HandResult] = []
        self._cache_ts: float = -10.0
        # Lightweight per-hand temporal smoothing state keyed by short-lived slot id
        self._next_slot = 0
        self._slots: Dict[int, dict] = {}

    def _ensure_loaded(self):
        if self._hands is not None or self._attempted:
            return self._hands
        self._attempted = True
        try:
            import mediapipe as mp

            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=self.model_complexity,  # 1 = full landmark model (fixes twisted splayed palms)
                min_detection_confidence=self.min_conf,
                min_tracking_confidence=0.55,
            )
            logger.info(
                "MediaPipe HandTracker loaded (max_hands=%d, complexity=%d)",
                self.max_hands, self.model_complexity,
            )
        except Exception as exc:
            logger.warning("HandTracker unavailable: %s", exc)
            self._hands = None
        return self._hands

    def _smooth_hands(
        self,
        raw_items: List[Tuple[HandResult, List[Tuple[float, float]], Tuple[float, float], float]],
        w: int,
        h: int,
        now: float,
    ) -> List[HandResult]:
        """Match detected hands to recent slots for jitter-free landmarks & stable counts."""
        # Prune stale slots (>0.45s unseen)
        for sid in list(self._slots.keys()):
            if (now - self._slots[sid]["ts"]) > 0.45:
                self._slots.pop(sid, None)

        used_slots = set()
        smoothed: List[HandResult] = []
        for res, lm_norm, palm_px, ps_px in raw_items:
            best_sid = None
            best_d = 1e9
            for sid, st in self._slots.items():
                if sid in used_slots:
                    continue
                d = float(np.hypot(palm_px[0] - st["palm"][0], palm_px[1] - st["palm"][1]))
                if d < max(ps_px, st["ps"], 24.0) * 1.15 and d < best_d:
                    best_d = d
                    best_sid = sid

            if best_sid is not None:
                used_slots.add(best_sid)
                st = self._slots[best_sid]
                prev_lm = st["lm_norm"]
                # Fast responsive EMA (alpha=0.72) keeps waving hands snappy while killing jitter
                alpha = 0.72
                lm_s = [
                    (alpha * nx + (1.0 - alpha) * px, alpha * ny + (1.0 - alpha) * py)
                    for (nx, ny), (px, py) in zip(lm_norm, prev_lm)
                ]
                n_up, raised, gesture = _count_fingers(lm_s, res.handedness, aspect=w / max(float(h), 1.0))
                hist: Deque[Tuple[int, str, Tuple[int, ...]]] = st["hist"]
                hist.append((n_up, gesture, tuple(raised)))
                # 3-frame majority vote eliminates 1-frame 5/5 <-> 4/5 flicker
                counts: Dict[int, int] = {}
                for hn, _, _ in hist:
                    counts[hn] = counts.get(hn, 0) + 1
                win_n = max(counts.items(), key=lambda kv: kv[1])[0]
                if win_n != n_up:
                    for hn, hg, hr in reversed(hist):
                        if hn == win_n:
                            n_up, gesture, raised = hn, hg, list(hr)
                            break
                st["lm_norm"] = lm_s
                st["palm"] = palm_px
                st["ps"] = ps_px
                st["ts"] = now
            else:
                self._next_slot += 1
                sid = self._next_slot
                used_slots.add(sid)
                lm_s = lm_norm
                n_up, raised, gesture = _count_fingers(lm_s, res.handedness, aspect=w / max(float(h), 1.0))
                hist = deque([(n_up, gesture, tuple(raised))], maxlen=3)
                self._slots[sid] = {
                    "lm_norm": lm_s,
                    "palm": palm_px,
                    "ps": ps_px,
                    "ts": now,
                    "hist": hist,
                }

            lm_px = [(int(px * w), int(py * h)) for px, py in lm_s]
            xs = [p[0] for p in lm_px]
            ys = [p[1] for p in lm_px]
            bbox = (max(0, min(xs) - 8), max(0, min(ys) - 8), min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8))
            smoothed.append(HandResult(
                landmarks=lm_px,
                handedness=res.handedness,
                fingers_up=n_up,
                raised_tips=raised,
                gesture=gesture,
                bbox=bbox,
                score=res.score,
            ))
        return smoothed

    def detect(self, frame_bgr: np.ndarray, now: float, max_age: float = 0.06) -> List[HandResult]:
        if (now - self._cache_ts) < max_age:
            return self._cache
        hands = self._ensure_loaded()
        if hands is None:
            return []
        self._cache_ts = now
        h, w = frame_bgr.shape[:2]
        # Keep higher resolution (up to 960px wide) with INTER_AREA so splayed/distant fingers stay crisp
        scale = min(1.0, 960.0 / max(w, 1))
        small = (
            cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        raw_cands: List[Tuple[HandResult, Tuple[float, float], float]] = []
        norm_by_id: Dict[int, List[Tuple[float, float]]] = {}
        try:
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                labels = res.multi_handedness or []
                for idx, hlm in enumerate(res.multi_hand_landmarks):
                    handed = "Hand"
                    score = 1.0
                    if idx < len(labels) and labels[idx].classification:
                        cls0 = labels[idx].classification[0]
                        handed = cls0.label
                        score = float(getattr(cls0, "score", 1.0))
                    lm_norm = [(p.x, p.y) for p in hlm.landmark]
                    lm_px = [(int(p.x * w), int(p.y * h)) for p in hlm.landmark]
                    xs = [p[0] for p in lm_px]
                    ys = [p[1] for p in lm_px]
                    bbox = (max(0, min(xs) - 8), max(0, min(ys) - 8), min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8))
                    palm_px = (lm_norm[9][0] * w, lm_norm[9][1] * h)
                    ps_px = max(float(np.hypot((lm_norm[9][0] - lm_norm[0][0]) * w, (lm_norm[9][1] - lm_norm[0][1]) * h)), 12.0)
                    n_up, raised, gesture = _count_fingers(lm_norm, handed, aspect=w / max(float(h), 1.0))
                    hr = HandResult(
                        landmarks=lm_px,
                        handedness=handed,
                        fingers_up=n_up,
                        raised_tips=raised,
                        gesture=gesture,
                        bbox=bbox,
                        score=score,
                    )
                    raw_cands.append((hr, palm_px, ps_px))
                    norm_by_id[id(hr)] = lm_norm
        except Exception as exc:
            logger.debug("HandTracker process error: %s", exc)

        deduped = _deduplicate_hands(raw_cands)
        if deduped:
            packed = [(hr, norm_by_id[id(hr)], palm_px, ps_px) for hr, palm_px, ps_px in deduped]
            out = self._smooth_hands(packed, w, h, now)
        else:
            out = []
        self._cache = out
        return out

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
        self._slots.clear()


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 3) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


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
    placed: List[Tuple[int, int, int, int]] = [(10, 10, min(w, 220), 42)]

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

        # Compact #141418 gesture / finger count badge with collision avoidance
        bx1, by1, _, by2 = hand.bbox
        label = f"{hand.gesture} | {hand.fingers_up}/5"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bw, bh = tw + 18, th + 10
        px1 = max(2, min(w - bw - 2, bx1))
        py1 = max(4, by1 - bh - 6)
        rect = (px1, py1, px1 + bw, py1 + bh)
        if any(_rects_overlap(rect, p) for p in placed):
            below_y = min(h - bh - 4, by2 + 6)
            cand_below = (px1, below_y, px1 + bw, below_y + bh)
            cand_up = (px1, max(4, py1 - bh - 4), px1 + bw, max(4, py1 - bh - 4) + bh)
            if not any(_rects_overlap(cand_up, p) for p in placed):
                rect = cand_up
            elif not any(_rects_overlap(cand_below, p) for p in placed):
                rect = cand_below
        placed.append(rect)
        rx1, ry1, rx2, ry2 = rect
        b_layer = out.copy()
        cv2.rectangle(b_layer, (rx1, ry1), (rx2, ry2), dark_rim, -1)
        cv2.addWeighted(b_layer, 0.86, out, 0.14, 0, out)
        cv2.rectangle(out, (rx1, ry1 + 2), (rx1 + 3, ry2 - 2), amber if hand.fingers_up == 5 else teal, -1)
        cv2.putText(out, label, (rx1 + 9, ry1 + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, bright, 1, cv2.LINE_AA)
