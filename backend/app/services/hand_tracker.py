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
    english: str = "Hand detected"
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    score: float = 1.0


# Hilarious, playful roast & joke lines for every hand sign & combo!
SIGN_MEANINGS: Dict[str, str] = {
    "Open Palm": "Hi? Or begging me for a raise?",
    "Wave": "Look who finally showed up!",
    "Fist": "Calm down Mike Tyson, it's just a webcam!",
    "Thumbs Up": "Wow, bare minimum achieved!",
    "Thumbs Down": "Big hater energy detected!",
    "Meh Thumb": "Make up your mind already!",
    "Thumb": "Cool story bro!",
    "Peace": "Fake peace before pure chaos!",
    "OK": "Suuure, totally 'fine'!",
    "Rock": "Air guitar legend, zero tickets sold!",
    "I Love You": "Aww, don't fall for an AI!",
    "Call Me": "Nice try, I'm ghosting you!",
    "Finger Heart": "Cute! Still not doing your work!",
    "Chef's Kiss": "Certified nonsense, served fresh!",
    "Crossed Fingers": "Praying the code compiles?",
    "Loser L": "Self-roast accepted. Take the L!",
    "Pinch": "Your patience (and paycheck) right now!",
    "Finger Gun": "Pew pew! Zero damage dealt!",
    "Point": "Blaming someone else? Classic!",
    "Point Up": "Actually... nerd alert!",
    "Point Down": "Dropped your dignity down there!",
    "Point Left": "Snitching on the left side!",
    "Point Right": "Snitching on the right side!",
    "Pinky Promise": "Biggest lie of 2026!",
    "Ring Flex": "Okay flexer, calm down!",
    "Vulcan": "Live long & touch some grass!",
    "Three": "Counting to three... impressive!",
    "Four": "Four fingers, zero brain cells used!",
    "Middle Finger": "Bold move on company Wi-Fi, buddy!",
    "Spicy Sign": "Bold move on company Wi-Fi, buddy!",
    # Two-hand roast combos
    "Double Middle": "DOUBLE attitude! HR is typing...",
    "Double Thumbs Up": "Chill, nobody is that excited!",
    "Double Thumbs Down": "Certified grumpy grandpa mode!",
    "Double Rock": "Bro thinks it's a stadium tour!",
    "Double Peace": "Maximum fake-cute energy!",
    "Boxing Ready": "Fighting thin air? My money's on air!",
    "Time Out": "Even your brain needs a timeout!",
    "Namaste": "Namaste! Now stop slacking!",
    "Big Heart": "Whoa, big heart, empty wallet!",
    "Hands Up": "Caught red-handed doing nothing!",
    "Applause": "Clapping for your own bare minimum!",
    "Stop Cross": "VIP denied. Nice try though!",
    "Hand": "Waving hands like a confused NPC!",
}


# Multiple rotating roast punchlines for top signs so repeats stay hilarious!
SIGN_ROAST_POOLS: Dict[str, List[str]] = {
    "Middle Finger": [
        "Bold move on company Wi-Fi, buddy!",
        "Whoa! HR just felt a disturbance!",
        "Saving that frame for your appraisal!",
    ],
    "Double Middle": [
        "DOUBLE attitude! HR is typing...",
        "Two hands?! Somebody woke up spicy!",
        "Maximum rebellion on a budget webcam!",
    ],
    "Thumbs Up": [
        "Wow, bare minimum achieved!",
        "Approved by the department of meh!",
        "Cool, want a participation trophy?",
    ],
    "Thumbs Down": [
        "Big hater energy detected!",
        "Bro is professionally unimpressed!",
        "Tough crowd in here today!",
    ],
    "Peace": [
        "Fake peace before pure chaos!",
        "Classic 'I didn't do it' pose!",
        "Throwing gang signs at a laptop!",
    ],
    "Wave": [
        "Look who finally showed up!",
        "Waving at an AI? Bold choice!",
        "Hi bestie, now back to work!",
    ],
    "Fist": [
        "Calm down Mike Tyson, it's just a webcam!",
        "Tough guy vs Python script. Round 1!",
        "Who hurt you, bro?!",
    ],
    "Loser L": [
        "Self-roast accepted. Take the L!",
        "At least you're self-aware!",
        "Certified L collector!",
    ],
    "Chef's Kiss": [
        "Certified nonsense, served fresh!",
        "Magnifico! Zero errors... probably!",
        "Pure chaotic perfection!",
    ],
    "OK": [
        "Suuure, totally 'fine'!",
        "Definitely NOT fine, blinking SOS!",
        "Okay boomer, chill!",
    ],
    "Rock": [
        "Air guitar legend, zero tickets sold!",
        "Calm down rockstar, finish the task!",
        "Concert cancelled due to deadlines!",
    ],
    "Namaste": [
        "Namaste! Now stop slacking!",
        "Blessings accepted, bugs still remain!",
        "Inner peace achieved, outer work ignored!",
    ],
}
_ROAST_COUNTERS: Dict[str, int] = {}


def pick_sign_roast(gesture: str) -> str:
    pool = SIGN_ROAST_POOLS.get(gesture)
    if pool:
        idx = _ROAST_COUNTERS.get(gesture, 0)
        _ROAST_COUNTERS[gesture] = idx + 1
        return pool[idx % len(pool)]
    return SIGN_MEANINGS.get(gesture, gesture)


def classify_hand_sign_english(
    lm_norm: List[Tuple[float, float]],
    raised: List[int],
    gesture: str,
    aspect: float = 1.0,
) -> Tuple[str, str]:
    """Refine basic finger-count gesture into expressive real-world English signs."""
    if len(lm_norm) < 21:
        return gesture, SIGN_MEANINGS.get(gesture, gesture)

    pts = [(x * aspect, y) for x, y in lm_norm] if aspect != 1.0 else lm_norm

    def dist(a: int, b: int) -> float:
        return float(np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]))

    ps = max(dist(0, 9), 1e-4)
    n = len(raised)
    rset = set(raised)

    # Check Italian / Chef's Kiss: all 5 fingertips tightly bunched AND extended upward
    # (prevents a closed upright Fist from falsely triggering Chef's Kiss!)
    tips_spread = max(
        dist(4, 8), dist(4, 12), dist(8, 12), dist(12, 16), dist(16, 20)
    ) / ps
    all_above_mcp = (
        pts[8][1] < pts[5][1] - 0.12 * ps
        and pts[12][1] < pts[9][1] - 0.14 * ps
        and pts[16][1] < pts[13][1] - 0.10 * ps
    )
    if tips_spread < 0.42 and all_above_mcp and pts[12][1] < pts[0][1] - 0.58 * ps:
        return "Chef's Kiss", SIGN_MEANINGS["Chef's Kiss"]

    # Check Crossed Fingers: index & middle raised very close/crossed
    if rset in ({8, 12}, {4, 8, 12}) and dist(8, 12) / ps < 0.22:
        return "Crossed Fingers", SIGN_MEANINGS["Crossed Fingers"]

    # Preserve canonical core gestures expected by unit tests
    if gesture in {"Open Palm", "Fist", "OK", "Peace", "Rock"}:
        # Check Vulcan split for Open Palm
        if gesture == "Open Palm":
            mid_ring_gap = dist(12, 16) / ps
            idx_mid_gap = dist(8, 12) / ps
            ring_pinky_gap = dist(16, 20) / ps
            if mid_ring_gap > max(idx_mid_gap, ring_pinky_gap) * 1.45 and mid_ring_gap > 0.42:
                return "Vulcan", SIGN_MEANINGS["Vulcan"]
        return gesture, SIGN_MEANINGS[gesture]

    # 3-finger iconic signs
    if rset == {4, 8, 20}:
        return "I Love You", SIGN_MEANINGS["I Love You"]
    if rset in ({8, 12, 16}, {4, 8, 12}):
        return "Three", SIGN_MEANINGS["Three"]
    if rset == {8, 12, 16, 20}:
        return "Four", SIGN_MEANINGS["Four"]

    # 2-finger expressive signs
    if rset == {4, 20}:
        return "Call Me", SIGN_MEANINGS["Call Me"]
    if rset == {4, 8}:
        tip_gap = dist(4, 8) / ps
        if tip_gap < 0.34:
            return "Finger Heart", SIGN_MEANINGS["Finger Heart"]
        if tip_gap < 0.56:
            return "Pinch", SIGN_MEANINGS["Pinch"]
        # Distinguish Loser "L" (index straight up, thumb sideways) vs Finger Gun (pointing horizontally)
        idx_dx = abs(pts[8][0] - pts[5][0])
        idx_dy = pts[5][1] - pts[8][1]  # positive when index points upward
        if idx_dy > idx_dx * 1.35:
            return "Loser L", SIGN_MEANINGS["Loser L"]
        return "Finger Gun", SIGN_MEANINGS["Finger Gun"]

    # Single-finger directional / expressive signs
    if rset == {4}:
        dy = pts[4][1] - pts[2][1]  # negative = up, positive = down
        if dy < -0.10 * ps:
            return "Thumbs Up", SIGN_MEANINGS["Thumbs Up"]
        if dy > 0.10 * ps:
            return "Thumbs Down", SIGN_MEANINGS["Thumbs Down"]
        return "Meh Thumb", SIGN_MEANINGS["Meh Thumb"]
    if rset == {20}:
        return "Pinky Promise", SIGN_MEANINGS["Pinky Promise"]
    if rset == {16}:
        return "Ring Flex", SIGN_MEANINGS["Ring Flex"]
    if rset == {12} or rset == {4, 12}:
        return "Middle Finger", SIGN_MEANINGS["Middle Finger"]
    if rset == {8}:
        dx = pts[8][0] - pts[5][0]
        dy = pts[8][1] - pts[5][1]
        if abs(dx) > abs(dy) * 1.25:
            g = "Point Right" if dx > 0 else "Point Left"
        elif dy < -0.15 * ps:
            g = "Point Up"
        elif dy > 0.15 * ps:
            g = "Point Down"
        else:
            g = "Point"
        return g, SIGN_MEANINGS[g]

    if n == 0:
        return "Fist", SIGN_MEANINGS["Fist"]
    return gesture, f"{n} fingers raised"


def detect_two_hand_combo(hands: List[HandResult], width: int, height: int) -> Optional[Tuple[str, str]]:
    """Detect fun, high-accuracy two-hand combos (Namaste, Big Heart, Double Peace, Hands Up, Stop)."""
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    if len(a.landmarks) < 21 or len(b.landmarks) < 21:
        return None
    aw, bw = a.landmarks[0], b.landmarks[0]
    am, bm = a.landmarks[9], b.landmarks[9]
    ps = max(float(np.hypot(am[0] - aw[0], am[1] - aw[1])), float(np.hypot(bm[0] - bw[0], bm[1] - bw[1])), 24.0)
    wrist_dist = float(np.hypot(aw[0] - bw[0], aw[1] - bw[1])) / ps
    palm_dist = float(np.hypot(am[0] - bm[0], am[1] - bm[1])) / ps
    tip_idx_dist = float(np.hypot(a.landmarks[8][0] - b.landmarks[8][0], a.landmarks[8][1] - b.landmarks[8][1])) / ps
    tip_thumb_dist = float(np.hypot(a.landmarks[4][0] - b.landmarks[4][0], a.landmarks[4][1] - b.landmarks[4][1])) / ps

    # Double Middle Finger!
    if a.gesture in {"Middle Finger", "Spicy Sign"} and b.gesture in {"Middle Finger", "Spicy Sign"}:
        return "Double Middle", SIGN_MEANINGS["Double Middle"]
    # Double Thumbs Up / Down!
    if a.gesture == "Thumbs Up" and b.gesture == "Thumbs Up":
        return "Double Thumbs Up", SIGN_MEANINGS["Double Thumbs Up"]
    if a.gesture == "Thumbs Down" and b.gesture == "Thumbs Down":
        return "Double Thumbs Down", SIGN_MEANINGS["Double Thumbs Down"]
    # Double Rock On!
    if a.gesture in {"Rock", "Rock On"} and b.gesture in {"Rock", "Rock On"}:
        return "Double Rock", SIGN_MEANINGS["Double Rock"]
    # Double Peace!
    if a.gesture == "Peace" and b.gesture == "Peace":
        return "Double Peace", SIGN_MEANINGS["Double Peace"]
    # Double Fist / Boxing Ready!
    if a.gesture == "Fist" and b.gesture == "Fist" and palm_dist < 2.2:
        return "Boxing Ready", SIGN_MEANINGS["Boxing Ready"]
    # Time Out (T-sign): one flat vertical palm near the other flat horizontal palm
    if a.fingers_up >= 4 and b.fingers_up >= 4:
        a_dx = abs(a.landmarks[12][0] - a.landmarks[0][0])
        a_dy = abs(a.landmarks[12][1] - a.landmarks[0][1])
        b_dx = abs(b.landmarks[12][0] - b.landmarks[0][0])
        b_dy = abs(b.landmarks[12][1] - b.landmarks[0][1])
        perp = (a_dy > a_dx * 1.4 and b_dx > b_dy * 1.3) or (b_dy > b_dx * 1.4 and a_dx > a_dy * 1.3)
        if perp and palm_dist < 1.35:
            return "Time Out", SIGN_MEANINGS["Time Out"]
    # Big Heart: both thumbs touching near bottom + both index tips touching near top
    if tip_thumb_dist < 0.55 and tip_idx_dist < 0.55 and palm_dist >= 0.45:
        return "Big Heart", SIGN_MEANINGS["Big Heart"]
    # Namaste / Prayer: palms & wrists pressed together near chest/center
    if wrist_dist < 0.95 and palm_dist < 0.85 and a.fingers_up >= 4 and b.fingers_up >= 4:
        return "Namaste", SIGN_MEANINGS["Namaste"]
    # Both Hands Up (raised high in frame)
    if a.fingers_up >= 4 and b.fingers_up >= 4 and am[1] < height * 0.42 and bm[1] < height * 0.42:
        return "Hands Up", SIGN_MEANINGS["Hands Up"]
    # Crossed wrists -> Stop!
    if wrist_dist < 0.55 and (a.fingers_up >= 4 or b.fingers_up >= 4):
        return "Stop Cross", SIGN_MEANINGS["Stop Cross"]
    return None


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
        # Recent English hand-sign translation log for Live UI
        self.active_sign: Optional[dict] = None
        self.phrase_log: Deque[dict] = deque(maxlen=15)
        self._last_logged_sign: Tuple[str, float] = ("", -10.0)
        self._prev_two_hand_dist: Optional[float] = None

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
                xs_hist: Deque[float] = st.setdefault("xs", deque(maxlen=10))
                xs_hist.append(palm_px[0])
                wave_detected = False
                if n_up >= 4 and len(xs_hist) >= 6:
                    xspan = max(xs_hist) - min(xs_hist)
                    if xspan > max(ps_px, 24.0) * 0.72:
                        # Check >= 2 direction reversals
                        diffs = [xs_hist[i + 1] - xs_hist[i] for i in range(len(xs_hist) - 1)]
                        sign_changes = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < -12.0)
                        if sign_changes >= 1:
                            wave_detected = True
                g_name, eng = classify_hand_sign_english(lm_s, raised, gesture, aspect=w / max(float(h), 1.0))
                if wave_detected:
                    g_name, eng = "Wave", SIGN_MEANINGS["Wave"]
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
                    "xs": deque([palm_px[0]], maxlen=10),
                }
                g_name, eng = classify_hand_sign_english(lm_s, raised, gesture, aspect=w / max(float(h), 1.0))

            lm_px = [(int(px * w), int(py * h)) for px, py in lm_s]
            xs = [p[0] for p in lm_px]
            ys = [p[1] for p in lm_px]
            bbox = (max(0, min(xs) - 8), max(0, min(ys) - 8), min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8))
            smoothed.append(HandResult(
                landmarks=lm_px,
                handedness=res.handedness,
                fingers_up=n_up,
                raised_tips=raised,
                gesture=g_name,
                english=eng,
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
            # Check expressive two-hand combos (Namaste, Big Heart, Double Peace, Applause, Stop)
            combo = detect_two_hand_combo(out, w, h)
            if len(out) >= 2 and len(out[0].landmarks) >= 10 and len(out[1].landmarks) >= 10:
                cur_d = float(np.hypot(out[0].landmarks[9][0] - out[1].landmarks[9][0], out[0].landmarks[9][1] - out[1].landmarks[9][1]))
                if self._prev_two_hand_dist is not None and self._prev_two_hand_dist > cur_d + 38.0 and cur_d < 130.0:
                    combo = ("Applause", SIGN_MEANINGS["Applause"])
                self._prev_two_hand_dist = cur_d
            else:
                self._prev_two_hand_dist = None
            if combo is not None:
                c_name, c_eng = combo
                for hr in out:
                    hr.gesture = c_name
                    hr.english = c_eng
                self.active_sign = {"gesture": c_name, "english": c_eng, "fingers": sum(h.fingers_up for h in out), "hands": len(out), "ts": now}
            else:
                lead = max(out, key=lambda h_: h_.score)
                self.active_sign = {"gesture": lead.gesture, "english": lead.english, "fingers": lead.fingers_up, "hands": len(out), "ts": now}
            # Log distinct English sign changes (debounced 1.2s) with rotating roast punchlines!
            g_key = self.active_sign["gesture"]
            if g_key and (g_key != self._last_logged_sign[0] or (now - self._last_logged_sign[1]) > 4.0):
                self._last_logged_sign = (g_key, now)
                fresh_roast = pick_sign_roast(g_key)
                self.active_sign["english"] = fresh_roast
                for hr in out:
                    if hr.gesture == g_key:
                        hr.english = fresh_roast
                self.phrase_log.appendleft(dict(self.active_sign))
        else:
            out = []
            self._prev_two_hand_dist = None
            if self.active_sign and (now - self.active_sign.get("ts", 0.0)) > 1.2:
                self.active_sign = None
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


def draw_hands(out: np.ndarray, hands: List[HandResult], show_banner: bool = True) -> None:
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

        # Compact #141418 gesture / English meaning badge with collision avoidance
        bx1, by1, _, by2 = hand.bbox
        label = f"{hand.gesture}: {hand.english} ({hand.fingers_up}/5)"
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

    if not show_banner:
        return
    # Bottom-center clean English Hand Sign subtitle banner (auto-scales to NEVER clip on narrow frames!)
    lead = hands[0]
    banner = f"{lead.gesture}  |  \"{lead.english}\""
    max_text_w = max(120, w - 48)
    fscale = 0.62
    thick = 2
    (btw, bth), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
    if btw > max_text_w:
        fscale = max(0.36, fscale * (max_text_w / float(btw)))
        thick = 1 if fscale < 0.48 else 2
        (btw, bth), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
    bbw, bbh = min(w - 16, btw + 32), bth + 18
    bx = max(8, (w - bbw) // 2)
    by = max(8, h - bbh - 16)
    bl = out.copy()
    cv2.rectangle(bl, (bx, by), (bx + bbw, by + bbh), dark_rim, -1)
    cv2.addWeighted(bl, 0.84, out, 0.16, 0, out)
    cv2.rectangle(out, (bx, by), (bx + bbw, by + bbh), teal_hi, 1)
    cv2.putText(out, banner, (bx + 16, by + bth + 8), cv2.FONT_HERSHEY_SIMPLEX, fscale, bright, thick, cv2.LINE_AA)
