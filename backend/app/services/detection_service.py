"""Computer vision detection and tracking service using Ultralytics YOLO + ByteTrack."""

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

PERSON_CLASS_ID = 0

# Curated high-contrast enterprise BGR palette for anonymous tracking IDs
_TRACK_PALETTE: List[Tuple[int, int, int]] = [
    (246, 130, 59),   # Blue
    (129, 185, 16),   # Emerald
    (11, 158, 245),   # Amber
    (246, 92, 139),   # Violet
    (212, 182, 6),    # Cyan
    (153, 72, 236),   # Pink
    (94, 197, 34),    # Green
    (22, 115, 249),   # Orange
    (248, 189, 56),   # Sky
    (166, 184, 20),   # Teal
]

_inference_semaphore: Optional[threading.Semaphore] = None
_sem_lock = threading.Lock()


def get_inference_semaphore() -> threading.Semaphore:
    global _inference_semaphore
    with _sem_lock:
        if _inference_semaphore is None:
            _inference_semaphore = threading.Semaphore(max(1, settings.max_concurrent_inference))
        return _inference_semaphore


def resolve_device(requested: Optional[str] = None) -> str:
    """Resolve 'auto' to cuda > mps > cpu with safe CPU fallback."""
    dev = (requested or settings.device or "auto").strip().lower()
    if dev != "auto":
        return dev
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def resolve_tracker_config(tracker_name: Optional[str] = None) -> str:
    """Resolve custom tuned ByteTrack YAML if present, else Ultralytics default."""
    name = tracker_name or settings.tracker
    if os.path.exists(name):
        return os.path.abspath(name)
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidate = os.path.join(backend_dir, name)
    if os.path.exists(candidate):
        return candidate
    return "bytetrack.yaml"


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _containment(small: Tuple[float, float, float, float], big: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(small[0], big[0]), max(small[1], big[1])
    ix2, iy2 = min(small[2], big[2]), min(small[3], big[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_s = max(0.0, small[2] - small[0]) * max(0.0, small[3] - small[1])
    return inter / area_s if area_s > 0 else 0.0


def resolve_model_candidates(model_name: str) -> List[str]:
    """Return ordered list of model paths/names to try (preferring strongest local weights)."""
    candidates: List[str] = []
    local_dir = settings.models_dir
    for name in (model_name, "yolov8m.pt", "yolov8s.pt", "yolov8n.pt"):
        local_path = os.path.join(local_dir, name)
        if os.path.exists(local_path) and local_path not in candidates:
            candidates.append(local_path)
        if os.path.exists(name) and name not in candidates:
            candidates.append(name)
        if name not in candidates:
            candidates.append(name)
    return candidates


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 6,
    thickness: int = -1,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


_SKELETON_EDGES = [
    # Arms
    (5, 7), (7, 9), (6, 8), (8, 10),
    # Shoulders & hips
    (5, 6), (11, 12),
    # Legs
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _draw_skeleton(
    out: np.ndarray,
    kps: List[Tuple[float, float, float]],
    color: Tuple[int, int, int],
    bbox: Optional[Tuple[float, float, float, float]] = None,
    glow_layer: Optional[np.ndarray] = None,
    frame_h: int = 0,
) -> None:
    """Draw a refined, surgical CV wireframe skeleton (no cartoon face circles or floating hip bars)."""
    if not kps or len(kps) < 17:
        return

    h_lim = frame_h if frame_h > 0 else out.shape[0]
    pad = 0.10
    min_x = min_y = -1e9
    max_x = max_y = 1e9
    if bbox is not None:
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        min_x, max_x = bbox[0] - bw * pad, bbox[2] + bw * pad
        min_y, max_y = bbox[1] - bh * pad, bbox[3] + bh * pad

    def valid(idx: int, thr: float = 0.55) -> bool:
        x, y, c = kps[idx]
        return c >= thr and (min_x <= x <= max_x) and (min_y <= y <= max_y) and (0 <= y <= h_lim - 2)

    # Signal Teal-tinted surgical wireframe matching VisionTrack Obsidian/Teal UI
    teal_wire = (191, 212, 45)  # #2DD4BF BGR
    wire = (
        int(color[0] * 0.35 + teal_wire[0] * 0.65),
        int(color[1] * 0.35 + teal_wire[1] * 0.65),
        int(color[2] * 0.35 + teal_wire[2] * 0.65),
    )
    bright = (245, 244, 244)
    dark_rim = (24, 20, 20)  # #141418 BGR

    has_knees = valid(13, 0.50) or valid(14, 0.50)
    has_ankles = valid(15, 0.50) or valid(16, 0.50)
    # Hide floating disembodied hips/pelvis when lower body is cropped off bottom edge
    show_hips = has_knees or has_ankles or (
        valid(11, 0.62) and valid(12, 0.62)
        and kps[11][1] < h_lim * 0.86 and kps[12][1] < h_lim * 0.86
    )

    neck: Optional[Tuple[int, int]] = None
    pelvis: Optional[Tuple[int, int]] = None
    if valid(5) and valid(6):
        neck = (int((kps[5][0] + kps[6][0]) / 2), int((kps[5][1] + kps[6][1]) / 2))
    if show_hips and valid(11, 0.55) and valid(12, 0.55):
        pelvis = (int((kps[11][0] + kps[12][0]) / 2), int((kps[11][1] + kps[12][1]) / 2))

    # Build anatomically validated bone pairs
    sh_w = float(np.hypot(kps[5][0] - kps[6][0], kps[5][1] - kps[6][1])) if (valid(5) and valid(6)) else 0.0
    max_limb = max(90.0, sh_w * 2.2) if sh_w > 15.0 else 1e9

    bone_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for i, j in _SKELETON_EDGES:
        # Skip hip/leg edges if hips are hidden (cropped torso)
        if not show_hips and (i in (11, 12, 13, 14, 15, 16) or j in (11, 12, 13, 14, 15, 16)):
            continue
        req = 0.55 if i < 11 and j < 11 else 0.50
        if valid(i, req) and valid(j, req):
            p1 = (int(kps[i][0]), int(kps[i][1]))
            p2 = (int(kps[j][0]), int(kps[j][1]))
            if (i, j) != (11, 12) and (i, j) != (5, 6):
                if float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) > max_limb:
                    continue
            bone_pairs.append((p1, p2))

    if neck and pelvis:
        max_torso = max(120.0, sh_w * 3.0) if sh_w > 15.0 else 1e9
        if float(np.hypot(pelvis[0] - neck[0], pelvis[1] - neck[1])) <= max_torso:
            bone_pairs.append((neck, pelvis))

    # Subtle head anchor ONLY (never draws a distracting circle over close-up faces/glasses!)
    face_pts = [(kps[i][0], kps[i][1]) for i in (0, 1, 2) if valid(i, 0.45)]
    head_center: Optional[Tuple[int, int]] = None
    is_closeup = sh_w >= 135.0
    head_r = 0
    if face_pts:
        head_center = (
            int(sum(p[0] for p in face_pts) / len(face_pts)),
            int(sum(p[1] for p in face_pts) / len(face_pts)),
        )
        if neck and head_center[1] < neck[1]:
            bone_pairs.append((neck, head_center))
        if not is_closeup and sh_w > 10.0:
            head_r = int(max(5, min(14, sh_w * 0.22)))

    # Whisper-subtle glow pass on shared buffer
    if glow_layer is not None:
        for p1, p2 in bone_pairs:
            cv2.line(glow_layer, p1, p2, color, 4, cv2.LINE_AA)
        if head_center and head_r > 0:
            cv2.circle(glow_layer, head_center, head_r, color, 2, cv2.LINE_AA)

    # Dark hairline shadow behind wire keeps lines crisp on bright white shirts/windows
    for p1, p2 in bone_pairs:
        cv2.line(out, p1, p2, dark_rim, 3, cv2.LINE_AA)
    # Surgical cool-tinted inner wireframe
    for p1, p2 in bone_pairs:
        cv2.line(out, p1, p2, wire, 1, cv2.LINE_AA)

    if head_center:
        if head_r > 0:
            cv2.circle(out, head_center, head_r, dark_rim, 2, cv2.LINE_AA)
            cv2.circle(out, head_center, head_r, wire, 1, cv2.LINE_AA)
        else:
            # Close-up: tiny precision anchor dot only (keeps face 100% clear)
            cv2.circle(out, head_center, 4, dark_rim, -1, cv2.LINE_AA)
            cv2.circle(out, head_center, 2, bright, -1, cv2.LINE_AA)

    # Precision dark-rimmed joint nodes
    node_idxs = range(5, 17) if show_hips else range(5, 11)
    for idx in node_idxs:
        req = 0.55 if idx < 11 else 0.50
        if valid(idx, req):
            pt = (int(kps[idx][0]), int(kps[idx][1]))
            cv2.circle(out, pt, 4, dark_rim, -1, cv2.LINE_AA)
            cv2.circle(out, pt, 3, color, -1, cv2.LINE_AA)
            cv2.circle(out, pt, 1, bright, -1, cv2.LINE_AA)
    if neck:
        cv2.circle(out, neck, 3, dark_rim, -1, cv2.LINE_AA)
        cv2.circle(out, neck, 2, bright, -1, cv2.LINE_AA)
    if pelvis:
        cv2.circle(out, pelvis, 3, dark_rim, -1, cv2.LINE_AA)
        cv2.circle(out, pelvis, 2, bright, -1, cv2.LINE_AA)


def _knee_angle_deg(
    hip: Tuple[float, float], knee: Tuple[float, float], ankle: Tuple[float, float]
) -> float:
    """Interior angle (degrees) at the knee joint between thigh and shin vectors."""
    v1x, v1y = hip[0] - knee[0], hip[1] - knee[1]
    v2x, v2y = ankle[0] - knee[0], ankle[1] - knee[1]
    n1 = float(np.hypot(v1x, v1y))
    n2 = float(np.hypot(v2x, v2y))
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return float(np.degrees(np.arccos(cos_a)))


def classify_posture(
    kps: List[Tuple[float, float, float]],
    bbox: Tuple[float, float, float, float],
    frame_h: int,
    shoulder_history: Optional[Dict[str, float]] = None,
) -> Tuple[str, bool]:
    """Classify posture accurately using signed thigh drop, thigh horizontal angle,
    knee-bend angle (catches side-profile seated people!), and true stand-up shoulder shift.

    Returns (posture, fall_detected) where posture is 'standing' | 'seated' | 'lying' | 'unknown'.
    """
    bw = max(1.0, bbox[2] - bbox[0])
    bh = max(1.0, bbox[3] - bbox[1])
    aspect = bh / bw
    h_f = max(float(frame_h), 1.0)
    has_kps = bool(kps and len(kps) >= 17)

    if not has_kps:
        if bbox[3] < h_f * 0.92 and aspect >= 1.85 and bh >= h_f * 0.25:
            return "standing", False
        return "unknown", False

    has_shoulders = kps[5][2] > 0.45 and kps[6][2] > 0.45
    has_hips = kps[11][2] > 0.45 and kps[12][2] > 0.45
    l_knee, r_knee = kps[13][2] > 0.45, kps[14][2] > 0.45
    has_knees = l_knee or r_knee
    l_ank, r_ank = kps[15][2] > 0.45, kps[16][2] > 0.45
    has_ankles = l_ank or r_ank

    if has_shoulders:
        sh_x = (kps[5][0] + kps[6][0]) / 2.0
        sh_y = (kps[5][1] + kps[6][1]) / 2.0
        sh_y_norm = sh_y / h_f
        # Smooth shoulder height before recording min/max so single-frame spikes don't flip posture
        if shoulder_history is not None and kps[5][2] > 0.60 and kps[6][2] > 0.60:
            ema = shoulder_history.get("ema", sh_y_norm)
            ema = 0.35 * sh_y_norm + 0.65 * ema
            shoulder_history["ema"] = ema
            smin = shoulder_history.get("min", ema)
            smax = shoulder_history.get("max", ema)
            shoulder_history["min"] = min(smin, ema)
            shoulder_history["max"] = max(smax, ema)
    else:
        return "unknown", False

    if has_hips:
        hip_x = (kps[11][0] + kps[12][0]) / 2.0
        hip_y = (kps[11][1] + kps[12][1]) / 2.0
        dx = abs(hip_x - sh_x)
        dy = abs(hip_y - sh_y)
        torso_h = max(dy, 1.0)

        if has_knees:
            knee_x = (
                (kps[13][0] + kps[14][0]) / 2.0
                if (l_knee and r_knee)
                else (kps[13][0] if l_knee else kps[14][0])
            )
            knee_y = (
                (kps[13][1] + kps[14][1]) / 2.0
                if (l_knee and r_knee)
                else (kps[13][1] if l_knee else kps[14][1])
            )
            # Strict fall check: horizontal torso + knees visible + wide bbox
            if dy < dx * 0.65 and aspect < 0.72:
                return "lying", True

            thigh_drop = knee_y - hip_y
            thigh_dx = abs(knee_x - hip_x)
            # Horizontal/raised thigh -> definitely seated (back-view & front-view)
            if thigh_drop < torso_h * 0.52:
                return "seated", False
            # Side-profile seated: thigh extends diagonally/horizontally away from hip
            if thigh_dx > max(thigh_drop, 1.0) * 0.65:
                return "seated", False

            if has_ankles:
                ank_y = (
                    (kps[15][1] + kps[16][1]) / 2.0
                    if (l_ank and r_ank)
                    else (kps[15][1] if l_ank else kps[16][1])
                )
                # Knee-bend angle check catches side-profile seated chair poses accurately
                angles = []
                if l_knee and l_ank and kps[11][2] > 0.45:
                    angles.append(_knee_angle_deg(kps[11][:2], kps[13][:2], kps[15][:2]))
                if r_knee and r_ank and kps[12][2] > 0.45:
                    angles.append(_knee_angle_deg(kps[12][:2], kps[14][:2], kps[16][:2]))
                if angles and min(angles) < 138.0:
                    return "seated", False
                total_leg_drop = ank_y - hip_y
                if total_leg_drop >= torso_h * 1.32 and thigh_drop >= torso_h * 0.58:
                    return "standing", False
                return "seated", False
            return ("standing", False) if thigh_drop >= torso_h * 0.62 else ("seated", False)

    # Lower body cropped out / occluded behind desk:
    # Require a LARGE true sit<->stand shoulder shift (>=24% frame height) so leaning down
    # over a tablet/keyboard never flips a seated person into 'standing'!
    if shoulder_history is not None and "min" in shoulder_history and "max" in shoulder_history:
        smin = shoulder_history["min"]
        smax = shoulder_history["max"]
        span = smax - smin
        if span >= 0.24:
            if sh_y_norm <= smin + span * 0.35:
                return "standing", False
            if sh_y_norm >= smax - span * 0.35:
                return "seated", False

    # Clearly standing close to camera filling top-to-bottom frame height
    if bbox[1] <= h_f * 0.03 and bh >= h_f * 0.85 and sh_y_norm <= 0.35:
        return "standing", False

    # Honest fallback: lower body is occluded, cannot reliably tell seated vs standing
    return "unknown", False


@dataclass
class Detection:
    """A single detected person with anonymous tracking info."""

    track_id: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    center: Tuple[float, float]
    foot_point: Tuple[float, float]
    camera_id: str
    session_id: str


@dataclass
class FrameResult:
    """Result of processing one frame."""

    camera_id: str
    session_id: str
    frame_id: int
    timestamp: float
    detections: List[Detection] = field(default_factory=list)
    annotated_frame: Optional[np.ndarray] = None
    inference_time_ms: float = 0.0
    capture_fps: float = 0.0
    dropped: bool = False


class DetectionService:
    """Loads a pretrained YOLO model and runs tuned ByteTrack-based person tracking.

    Each camera worker MUST own its own DetectionService instance so ByteTrack
    persistent state (`persist=True`) is never shared between different cameras.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        image_size: Optional[int] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        device: Optional[str] = None,
        tracker: Optional[str] = None,
    ):
        self.model_name = model_name or settings.model_name
        self.device = resolve_device(device)
        req_size = image_size or settings.image_size
        # Keep CPU fast while giving MPS/CUDA higher resolution for distant/small people
        self.image_size = min(req_size, 640) if self.device == "cpu" else req_size
        self.conf = conf if conf is not None else settings.confidence_threshold
        self.iou = iou if iou is not None else settings.iou_threshold
        self.tracker = resolve_tracker_config(tracker)
        self.model: Optional[YOLO] = None
        self._warmed_up = False
        self._load_error: Optional[str] = None
        # EMA smoothing cache: track_id -> (x1, y1, x2, y2)
        self._smooth_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        self._distractor_boxes: List[Tuple[float, float, float, float, float]] = []
        self._distractor_frame = -10
        # Optional lightweight Pose verifier (always runs on CPU to avoid known MPS Pose bug)
        self._pose_model: Optional[YOLO] = None
        self._pose_attempted = False
        self._seg_model: Optional[YOLO] = None
        self._seg_attempted = False
        self._seg_cache_ts: float = -10.0
        self._seg_cache_mask: Optional[np.ndarray] = None
        self._seg_cache_key: Tuple[int, ...] = ()
        self._seg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._pose_verdict_cache: Dict[int, Tuple[bool, float]] = {}  # track_id -> (is_human, ts)
        self._pose_attr_cache: Dict[int, dict] = {}  # track_id -> {posture, hands_up, fall, kps, head_box, ts}
        self._full_pose_cache: List[dict] = []
        self._full_pose_ts: float = -10.0
        self._pose_fusion_tracks: Dict[int, Tuple[Tuple[float, float, float, float], float]] = {}  # id -> (bbox, ts)
        self._recent_yolo_boxes: Dict[int, Tuple[Tuple[float, float, float, float], float]] = {}  # tid -> (bbox, ts)
        self._next_pose_fusion_id: int = 9001
        self._posture_history: Dict[int, Dict[str, float]] = {}  # track_id -> {'min': sh_y_norm, 'max': sh_y_norm}
        self._context_items: List[Tuple[int, Tuple[float, float, float, float], float]] = []

    def get_context_items(self) -> List[Tuple[int, Tuple[float, float, float, float], float]]:
        return list(self._context_items)

    def get_pose_attrs(self, track_id: int) -> Optional[dict]:
        return self._pose_attr_cache.get(track_id)

    def _ensure_pose_model(self) -> Optional[YOLO]:
        if self._pose_model is not None or self._pose_attempted:
            return self._pose_model
        self._pose_attempted = True
        for name in ("yolov8s-pose.pt", "yolov8n-pose.pt"):
            for cand in (os.path.join(settings.models_dir, name), name):
                if os.path.exists(cand):
                    try:
                        self._pose_model = YOLO(cand)
                        logger.info("Pose verifier loaded from %s (device=cpu)", cand)
                        return self._pose_model
                    except Exception as exc:
                        logger.warning("Pose verifier failed to load (%s): %s", cand, exc)
        return None

    def _ensure_seg_model(self) -> Optional[YOLO]:
        if self._seg_model is not None or self._seg_attempted:
            return self._seg_model
        self._seg_attempted = True
        for cand in (os.path.join(settings.models_dir, "yolov8n-seg.pt"), "yolov8n-seg.pt"):
            if os.path.exists(cand):
                try:
                    self._seg_model = YOLO(cand)
                    logger.info("Segmentation model loaded from %s (device=%s)", cand, self.device)
                    return self._seg_model
                except Exception as exc:
                    logger.warning("Segmentation model failed to load: %s", exc)
        return None

    def _build_target_alpha_mask(
        self,
        frame: np.ndarray,
        target_dets: List["Detection"],
        non_target_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Optional[np.ndarray]:
        """Compute a fast, exact pixel-aligned uint8 silhouette mask (HxW, 0 or 255)
        using res.masks.xy polygons (zero letterbox stretch, zero float32 allocs!)."""
        seg = self._ensure_seg_model()
        if seg is None or not target_dets:
            return None
        h, w = frame.shape[:2]
        now_s = time.monotonic()
        t_key = tuple(d.track_id for d in target_dets)
        if (
            self._seg_cache_mask is not None
            and self._seg_cache_mask.shape == (h, w)
            and self._seg_cache_key == t_key
            and (now_s - self._seg_cache_ts) < 0.12
        ):
            return self._seg_cache_mask

        try:
            res = seg.predict(
                frame, classes=[PERSON_CLASS_ID], imgsz=416, device=self.device, conf=0.30, verbose=False
            )[0]
        except Exception as exc:
            logger.debug("Segmentation error: %s", exc)
            return self._seg_cache_mask

        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return self._seg_cache_mask

        bxy = res.boxes.xyxy.cpu().numpy()
        polys = res.masks.xy  # list of (K, 2) pixel-space arrays exact to (h, w)!

        # Match each detection (targets + non-targets) strictly 1-to-1 to its exact mask
        all_boxes: List[Tuple[str, int, Tuple[float, float, float, float]]] = [
            ("t", i, d.bbox) for i, d in enumerate(target_dets)
        ]
        for j, nb in enumerate(non_target_bboxes or []):
            all_boxes.append(("n", j, nb))

        pairs: List[Tuple[float, int, int]] = []
        for ai, (_, _, abox) in enumerate(all_boxes):
            for mi in range(len(bxy)):
                mbox = (float(bxy[mi][0]), float(bxy[mi][1]), float(bxy[mi][2]), float(bxy[mi][3]))
                sc = _iou(abox, mbox)
                if sc >= 0.28:
                    pairs.append((sc, ai, mi))
        pairs.sort(reverse=True)

        assigned_mask: Dict[int, int] = {}
        used_m = set()
        for _, ai, mi in pairs:
            if ai in assigned_mask or mi in used_m:
                continue
            assigned_mask[ai] = mi
            used_m.add(mi)

        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        matched_targets = set()
        matched_target_boxes: List[Tuple[float, float, float, float]] = []
        for ai, (kind, idx, abox) in enumerate(all_boxes):
            if kind != "t":
                continue
            mi = assigned_mask.get(ai)
            if mi is None or mi >= len(polys):
                continue
            poly = polys[mi]
            if poly is not None and len(poly) >= 3:
                cv2.fillPoly(mask_u8, [poly.astype(np.int32)], 255)
                matched_targets.add(idx)
                matched_target_boxes.append(abox)

        # Gently dilate so raised hands / hair / shoulders never get clipped
        mask_u8 = cv2.dilate(mask_u8, self._seg_kernel, iterations=1)

        # Only reuse previous silhouette when the SAME target set is active and NOT heavily
        # overlapped by another matched target — never paint a jarring bright rectangle flash!
        same_targets = self._seg_cache_key == t_key
        prev_mask = (
            self._seg_cache_mask
            if (same_targets and self._seg_cache_mask is not None and self._seg_cache_mask.shape == (h, w))
            else None
        )
        for i, det in enumerate(target_dets):
            if i not in matched_targets and prev_mask is not None:
                if any(_iou(det.bbox, mb) >= 0.35 for mb in matched_target_boxes):
                    continue
                tx1, ty1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
                tx2, ty2 = min(w, int(det.bbox[2])), min(h, int(det.bbox[3]))
                if tx2 > tx1 and ty2 > ty1 and prev_mask[ty1:ty2, tx1:tx2].any():
                    mask_u8[ty1:ty2, tx1:tx2] = np.maximum(
                        mask_u8[ty1:ty2, tx1:tx2], prev_mask[ty1:ty2, tx1:tx2]
                    )

        # Fast C++ SIMD temporal smoothing eliminates frame-to-frame silhouette flicker!
        if prev_mask is not None:
            blended = cv2.addWeighted(prev_mask, 0.35, mask_u8, 0.65, 0)
            _, mask_u8 = cv2.threshold(blended, 110, 255, cv2.THRESH_BINARY)

        self._seg_cache_mask = mask_u8
        self._seg_cache_ts = now_s
        self._seg_cache_key = t_key
        return mask_u8

    def analyze_full_frame_poses(
        self,
        frame: np.ndarray,
        detections: List["Detection"],
        now: float,
        max_age: float = 0.25,
    ) -> Dict[int, dict]:
        """Run yolov8n-pose ONCE on the full frame and match skeletons to tracked IDs via IoU."""
        pose = self._ensure_pose_model()
        if pose is None:
            return {}
        if (now - self._full_pose_ts) >= max_age:
            self._full_pose_ts = now
            fresh: List[dict] = []
            try:
                res = pose.predict(frame, imgsz=640, device="cpu", conf=0.22, verbose=False)[0]
                if res.boxes is not None and res.keypoints is not None and res.keypoints.conf is not None:
                    bxy = res.boxes.xyxy.cpu().numpy()
                    bcf = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(bxy))
                    kxy = res.keypoints.xy.cpu().numpy()
                    kcf = res.keypoints.conf.cpu().numpy()
                    for b, bc, xy, k in zip(bxy, bcf, kxy, kcf):
                        b4 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                        kps = [(float(xy[i][0]), float(xy[i][1]), float(k[i])) for i in range(len(k))]
                        fresh.append({"bbox": b4, "kps": kps, "conf": float(bc)})
            except Exception as exc:
                logger.debug("Full-frame pose error: %s", exc)
            self._full_pose_cache = fresh

        # Strict 1-to-1 greedy IoU assignment: prevents a nearby backpack/jacket
        # (like #4) from stealing a real person's (#1) pose skeleton!
        pairs: List[Tuple[float, int, int]] = []
        for di, det in enumerate(detections):
            for pi, p in enumerate(self._full_pose_cache):
                score = _iou(det.bbox, p["bbox"])
                if score >= 0.35:
                    pairs.append((score, di, pi))
        pairs.sort(reverse=True)

        assigned_dets: Dict[int, dict] = {}
        used_poses = set()
        for score, di, pi in pairs:
            if di in assigned_dets or pi in used_poses:
                continue
            assigned_dets[di] = self._full_pose_cache[pi]
            used_poses.add(pi)

        h, w = frame.shape[:2]
        out: Dict[int, dict] = {}
        for di, det in enumerate(detections):
            best_p = assigned_dets.get(di)
            if best_p is None:
                continue

            raw_kps = best_p["kps"]
            prev = self._pose_attr_cache.get(det.track_id)
            # Responsive EMA smoothing (alpha=0.72) tracks fast arm/head motion accurately without lag
            if prev and prev.get("kps") and len(prev["kps"]) == len(raw_kps):
                alpha = 0.72
                kps = []
                for (nx, ny, nc), (px, py, pc) in zip(raw_kps, prev["kps"]):
                    if nc > 0.25 and pc > 0.25 and abs(nx - px) + abs(ny - py) < 120:
                        kps.append((alpha * nx + (1 - alpha) * px, alpha * ny + (1 - alpha) * py, nc))
                    else:
                        kps.append((nx, ny, nc))
            else:
                kps = raw_kps

            valid_all = sum(1 for _, _, c in kps if c > 0.35)
            head_sh = sum(1 for _, _, c in kps[:7] if c > 0.35)
            is_human = head_sh >= 2 or valid_all >= 4

            head_pts = [(x, y) for x, y, c in kps[:5] if c > 0.30]
            head_box: Optional[Tuple[int, int, int, int]] = None
            if head_pts:
                xs = [p[0] for p in head_pts]
                ys = [p[1] for p in head_pts]
                pad_h = max(14.0, (max(xs) - min(xs)) * 0.9)
                head_box = (
                    max(0, int(min(xs) - pad_h)),
                    max(0, int(min(ys) - pad_h * 1.1)),
                    min(w, int(max(xs) + pad_h)),
                    min(h, int(max(ys) + pad_h * 0.9)),
                )

            # Hands-up SOS check: strict threshold + clear elevation above head
            hands_up = False
            if kps[0][2] > 0.55 and kps[5][2] > 0.50 and kps[6][2] > 0.50 and kps[9][2] > 0.55 and kps[10][2] > 0.55:
                sh_w = max(20.0, float(np.hypot(kps[5][0] - kps[6][0], kps[5][1] - kps[6][1])))
                if kps[9][1] < kps[0][1] - sh_w * 0.25 and kps[10][1] < kps[0][1] - sh_w * 0.25:
                    hands_up = True

            # Anatomical posture & fall detection using signed thigh/shin geometry + shoulder baseline
            sh_hist = self._posture_history.setdefault(det.track_id, {})
            posture, fall = classify_posture(kps, det.bbox, h, shoulder_history=sh_hist)

            info = {
                "is_human": is_human,
                "posture": posture,
                "hands_up": hands_up,
                "fall": fall,
                "kps": kps,
                "head_box": head_box,
                "ts": now,
            }
            self._pose_attr_cache[det.track_id] = info
            self._pose_verdict_cache[det.track_id] = (is_human, now)
            out[det.track_id] = info
        return out

    @staticmethod
    def deduplicate_detections(
        detections: List["Detection"],
        prefer_ids: Optional[set] = None,
    ) -> List["Detection"]:
        """Merge/suppress duplicate split boxes covering the same physical person
        (e.g. face/head-only box #53 inside full-body edge box #25, OR #84 overlapping #22)
        WITHOUT suppressing distinct people standing/sitting behind another person."""
        if len(detections) <= 1:
            return detections
        pref = prefer_ids or set()
        suppressed = set()
        for i in range(len(detections)):
            if i in suppressed:
                continue
            a = detections[i]
            aa = max((a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]), 1.0)
            for j in range(i + 1, len(detections)):
                if j in suppressed:
                    continue
                b = detections[j]
                ba = max((b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]), 1.0)
                small, big, s_idx, b_idx = (a, b, i, j) if aa <= ba else (b, a, j, i)
                bw_big = max(big.bbox[2] - big.bbox[0], 1.0)
                bh_big = max(big.bbox[3] - big.bbox[1], 1.0)
                cont = _containment(small.bbox, big.bbox)
                iou = _iou(small.bbox, big.bbox)
                same_top = abs(small.bbox[1] - big.bbox[1]) <= bh_big * 0.16
                same_cx = abs(small.center[0] - big.center[0]) <= bw_big * 0.42
                same_left = abs(small.bbox[0] - big.bbox[0]) <= bw_big * 0.14
                same_right = abs(small.bbox[2] - big.bbox[2]) <= bw_big * 0.14
                # Case 1: Split head/face/arm duplicate tightly contained inside full-body box
                is_split_subbox = cont >= 0.78 and same_top and (same_cx or same_left or same_right)
                # Case 2: Heavy mutual overlap (same person jittering across 2 track IDs like #22/#84)
                is_overlap_dup = iou >= 0.42 or (cont >= 0.88 and abs(small.center[1] - big.center[1]) <= bh_big * 0.25)
                if not (is_split_subbox or is_overlap_dup):
                    continue
                # Preserve the established / lower-ID real YOLO track over a transient split, SAHI, or Pose-fusion box
                a_rank = (
                    0 if small.track_id >= 8500 else 1,
                    1 if small.track_id in pref else 0,
                    -small.track_id,
                )
                b_rank = (
                    0 if big.track_id >= 8500 else 1,
                    1 if big.track_id in pref else 0,
                    -big.track_id,
                )
                # Drop the smaller duplicate, keeping the full-body bbox; if the smaller box owns the
                # established ID (e.g. #22 inside #84), transplant the established ID onto the full box
                # ONLY when they have heavy mutual overlap (not a tiny face-only box).
                if is_overlap_dup and a_rank > b_rank and small.track_id < 8500:
                    big.track_id = small.track_id
                    big.confidence = max(big.confidence, small.confidence)
                suppressed.add(s_idx)
                if s_idx == i:
                    break
        return [d for idx, d in enumerate(detections) if idx not in suppressed]

    def fuse_missed_pose_detections(
        self,
        existing_dets: List["Detection"],
        camera_id: str,
        session_id: str,
        frame_h: int,
        now: float,
        min_conf: float = 0.50,
    ) -> Tuple[List["Detection"], Dict[int, dict]]:
        """Recover slumped/dark/corner humans missed by YOLO detector using high-confidence
        already-computed Pose detections — NEVER stealing IDs from active/recent YOLO tracks!"""
        # Remember recent YOLO boxes (1.8s grace) so a 1-frame YOLO blink never spawns #9017 over #46
        for d in existing_dets:
            if d.track_id < 9000:
                self._recent_yolo_boxes[d.track_id] = (d.bbox, now)
        for yid in list(self._recent_yolo_boxes.keys()):
            if (now - self._recent_yolo_boxes[yid][1]) > 1.8:
                self._recent_yolo_boxes.pop(yid, None)
        for fid in list(self._pose_fusion_tracks.keys()):
            if (now - self._pose_fusion_tracks[fid][1]) > 4.0:
                self._pose_fusion_tracks.pop(fid, None)

        recovered: List[Detection] = []
        pose_meta: Dict[int, dict] = {}
        used_fusion_ids = set()

        for p in self._full_pose_cache:
            pc = float(p.get("conf", 0.0))
            if pc < min_conf:
                continue
            kps = p.get("kps") or []
            head_sh = sum(1 for _, _, c in kps[:7] if c > 0.35)
            valid_all = sum(1 for _, _, c in kps if c > 0.35)
            if head_sh < 2 and valid_all < 4:
                continue
            pbox = p["bbox"]
            pcx, pcy = (pbox[0] + pbox[2]) * 0.5, (pbox[1] + pbox[3]) * 0.5
            # Skip any Pose box overlapping an active OR recently-seen YOLO detection
            if any(
                _iou(pbox, d.bbox) >= 0.18
                or _containment(pbox, d.bbox) >= 0.45
                or (d.bbox[0] <= pcx <= d.bbox[2] and d.bbox[1] <= pcy <= d.bbox[3])
                for d in existing_dets
            ):
                continue
            if any(_iou(pbox, r.bbox) >= 0.25 or _containment(pbox, r.bbox) >= 0.50 for r in recovered):
                continue
            if any(_iou(pbox, yb) >= 0.25 or _containment(pbox, yb) >= 0.50 for yb, _ in self._recent_yolo_boxes.values()):
                continue

            # Assign stable track ID via IoU matching against recent pose-fusion slots
            best_fid = None
            best_iou = 0.22
            for fid, (prev_box, _) in self._pose_fusion_tracks.items():
                if fid in used_fusion_ids:
                    continue
                sc = _iou(pbox, prev_box)
                if sc > best_iou:
                    best_iou = sc
                    best_fid = fid
            if best_fid is None:
                best_fid = self._next_pose_fusion_id
                self._next_pose_fusion_id += 1
            used_fusion_ids.add(best_fid)
            self._pose_fusion_tracks[best_fid] = (pbox, now)

            x1, y1, x2, y2 = self._smooth_bbox(best_fid, pbox)
            cx = (x1 + x2) * 0.5
            det = Detection(
                track_id=best_fid,
                bbox=(x1, y1, x2, y2),
                confidence=pc,
                center=(cx, (y1 + y2) * 0.5),
                foot_point=(cx, y2),
                camera_id=camera_id,
                session_id=session_id,
            )
            recovered.append(det)

            sh_hist = self._posture_history.setdefault(best_fid, {})
            posture, fall = classify_posture(kps, det.bbox, frame_h, shoulder_history=sh_hist)
            info = {
                "is_human": True,
                "posture": posture,
                "hands_up": False,
                "fall": fall,
                "kps": kps,
                "head_box": None,
                "ts": now,
            }
            self._pose_attr_cache[best_fid] = info
            self._pose_verdict_cache[best_fid] = (True, now)
            pose_meta[best_fid] = info

        return recovered, pose_meta

    def analyze_person_pose(
        self,
        frame: np.ndarray,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        now: float,
        max_age: float = 2.0,
    ) -> dict:
        """Run cached CPU pose analysis on a single crop for human verification,
        posture (standing/seated/lying), fall/hands-up signals, skeleton, and head box."""
        cached = self._pose_attr_cache.get(track_id)
        if cached is not None and (now - cached["ts"]) < max_age:
            return cached

        pose = self._ensure_pose_model()
        bw = max(1.0, bbox[2] - bbox[0])
        bh = max(1.0, bbox[3] - bbox[1])
        aspect = bh / bw
        fallback_posture = "lying" if aspect < 0.85 else ("seated" if aspect < 1.7 else "standing")
        if pose is None:
            info = {
                "is_human": True,
                "posture": fallback_posture,
                "hands_up": False,
                "fall": aspect < 0.78,
                "kps": [],
                "head_box": None,
                "ts": now,
            }
            self._pose_attr_cache[track_id] = info
            return info

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = max(12.0, bw * 0.15)
        pad_y = max(12.0, bh * 0.15)
        cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        cx2, cy2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
        if (cx2 - cx1) < 24 or (cy2 - cy1) < 24:
            info = {"is_human": False, "posture": "unknown", "hands_up": False, "fall": False, "kps": [], "head_box": None, "ts": now}
            self._pose_attr_cache[track_id] = info
            return info

        crop = frame[cy1:cy2, cx1:cx2]
        is_human = False
        posture = fallback_posture
        hands_up = False
        fall = False
        kps_out: List[Tuple[float, float, float]] = []
        head_box: Optional[Tuple[int, int, int, int]] = None

        try:
            res = pose.predict(crop, imgsz=256, device="cpu", conf=0.25, verbose=False)[0]
            if res.keypoints is not None and res.keypoints.conf is not None and len(res.keypoints.conf) > 0:
                confs = res.keypoints.conf.cpu().numpy()
                xys = res.keypoints.xy.cpu().numpy()
                # Pick highest-keypoint detection inside crop
                best_idx = int(np.argmax([(k > 0.35).sum() for k in confs]))
                k = confs[best_idx]
                xy = xys[best_idx]
                valid_all = int((k > 0.40).sum())
                head_shoulders = int((k[:7] > 0.40).sum())
                if head_shoulders >= 2 or valid_all >= 4:
                    is_human = True
                    kps_out = [(float(xy[i][0] + cx1), float(xy[i][1] + cy1), float(k[i])) for i in range(len(k))]

                    # Head box from nose/eyes/ears (indices 0..4) for head-only privacy blur
                    head_pts = [(xy[i][0] + cx1, xy[i][1] + cy1) for i in range(5) if k[i] > 0.30]
                    if head_pts:
                        xs = [p[0] for p in head_pts]
                        ys = [p[1] for p in head_pts]
                        pad_h = max(14.0, (max(xs) - min(xs)) * 0.9)
                        head_box = (
                            max(0, int(min(xs) - pad_h)),
                            max(0, int(min(ys) - pad_h * 1.1)),
                            min(w, int(max(xs) + pad_h)),
                            min(h, int(max(ys) + pad_h * 0.9)),
                        )

                    # Hands-up SOS check: both wrists (9, 10) clearly above nose (0)
                    if k[0] > 0.35 and k[9] > 0.35 and k[10] > 0.35:
                        if xy[9][1] < xy[0][1] - 10 and xy[10][1] < xy[0][1] - 10:
                            hands_up = True

                    # Posture: torso ratio & aspect
                    if aspect < 0.78:
                        posture = "lying"
                        fall = True
                    elif k[11] > 0.35 and k[12] > 0.35 and k[13] > 0.35 and k[14] > 0.35:
                        hip_y = (xy[11][1] + xy[12][1]) / 2.0
                        knee_y = (xy[13][1] + xy[14][1]) / 2.0
                        sh_y = (xy[5][1] + xy[6][1]) / 2.0 if (k[5] > 0.35 and k[6] > 0.35) else y1
                        torso_h = max(1.0, abs(hip_y - sh_y))
                        thigh_v = abs(knee_y - hip_y)
                        posture = "seated" if thigh_v < torso_h * 0.55 else "standing"
                    else:
                        # Only upper body visible (desk/seated occlusion)
                        posture = "seated" if aspect < 1.65 else "standing"
        except Exception as exc:
            logger.debug("Pose check error on track %d: %s", track_id, exc)
            is_human = True

        info = {
            "is_human": is_human,
            "posture": posture,
            "hands_up": hands_up,
            "fall": fall,
            "kps": kps_out,
            "head_box": head_box,
            "ts": now,
        }
        self._pose_attr_cache[track_id] = info
        self._pose_verdict_cache[track_id] = (is_human, now)
        return info

    def verify_human_crop(
        self, frame: np.ndarray, track_id: int, bbox: Tuple[float, float, float, float], now: float
    ) -> bool:
        """Verify an ambiguous person track has real human keypoints (rejects jackets/backpacks)."""
        cached = self._pose_verdict_cache.get(track_id)
        if cached is not None and (now - cached[1]) < (8.0 if cached[0] else 2.5):
            return cached[0]
        return bool(self.analyze_person_pose(frame, track_id, bbox, now)["is_human"])

    def load(self) -> None:
        if self.model is not None:
            return
        candidates = resolve_model_candidates(self.model_name)
        last_error: Optional[Exception] = None

        for name in candidates:
            try:
                logger.info(
                    "Loading YOLO model %s (device=%s, imgsz=%d, tracker=%s)",
                    name, self.device, self.image_size, os.path.basename(self.tracker),
                )
                model = YOLO(name)
                dummy = np.zeros((min(self.image_size, 320), min(self.image_size, 320), 3), dtype=np.uint8)
                try:
                    model.predict(
                        dummy,
                        classes=[PERSON_CLASS_ID],
                        conf=self.conf,
                        iou=self.iou,
                        imgsz=min(self.image_size, 320),
                        device=self.device,
                        verbose=False,
                    )
                except Exception as exc:
                    if self.device != "cpu":
                        logger.warning("Device %s warm-up failed (%s); falling back to cpu", self.device, exc)
                        self.device = "cpu"
                        self.image_size = min(self.image_size, 640)
                        model.predict(
                            dummy,
                            classes=[PERSON_CLASS_ID],
                            conf=self.conf,
                            iou=self.iou,
                            imgsz=320,
                            device="cpu",
                            verbose=False,
                        )
                    else:
                        logger.warning("YOLO warm-up warning: %s", exc)
                self.model = model
                self.model_name = os.path.basename(name)
                self._warmed_up = True
                self._load_error = None
                logger.info("YOLO model %s ready (device=%s)", self.model_name, self.device)
                return
            except Exception as exc:
                last_error = exc
                logger.warning("Failed to load model %s: %s", name, exc)

        self._load_error = str(last_error) if last_error else "Unknown model load error"
        logger.error("Could not load any YOLO model; last error: %s", last_error)
        if last_error:
            raise last_error
        raise RuntimeError(self._load_error)

    def set_tracker(self, tracker_name: str) -> str:
        """Switch between tuned ByteTrack and BoT-SORT cleanly."""
        resolved = resolve_tracker_config(tracker_name)
        self.tracker = resolved
        self.reset_tracker()
        logger.info("Switched tracker to %s", os.path.basename(resolved))
        return os.path.basename(resolved)

    def reset_tracker(self) -> None:
        self._smooth_boxes.clear()
        self._pose_verdict_cache.clear()
        self._pose_attr_cache.clear()
        self._full_pose_cache.clear()
        self._full_pose_ts = -10.0
        self._pose_fusion_tracks.clear()
        self._recent_yolo_boxes.clear()
        self._posture_history.clear()
        self._distractor_boxes.clear()
        self._context_items.clear()
        if self.model is not None and hasattr(self.model, "predictor") and self.model.predictor is not None:
            try:
                if hasattr(self.model.predictor, "trackers"):
                    self.model.predictor.trackers = []
            except Exception:
                pass

    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _smooth_bbox(self, track_id: int, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Adaptive jitter filter: very steady when stationary (kills box breathing), snappy when walking."""
        prev = self._smooth_boxes.get(track_id)
        if prev is None:
            self._smooth_boxes[track_id] = bbox
            return bbox
        max_delta = max(abs(n - p) for n, p in zip(bbox, prev))
        alpha = 0.22 if max_delta < 18.0 else (0.42 if max_delta < 45.0 else 0.68)
        smoothed = tuple(alpha * n + (1.0 - alpha) * p for n, p in zip(bbox, prev))
        self._smooth_boxes[track_id] = smoothed
        return smoothed  # type: ignore[return-value]

    def track_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        session_id: str,
        frame_id: int,
        timestamp: float,
        conf: Optional[float] = None,
        draw: bool = False,
    ) -> FrameResult:
        if self.model is None:
            self.load()

        conf_val = conf if conf is not None else self.conf
        # Keep detector confidence compatible with tuned ByteTrack track_high_thresh
        result = FrameResult(
            camera_id=camera_id,
            session_id=session_id,
            frame_id=frame_id,
            timestamp=timestamp,
        )

        sem = get_inference_semaphore()
        try:
            with sem:
                t0 = time.perf_counter()
                # Feed low-conf detections (down to 0.15) into ByteTrack so its built-in
                # two-stage association (track_high_thresh / track_low_thresh=0.15) actually
                # keeps confirmed partial/edge people locked during momentary dips to 0.25-0.34,
                # while new_track_thresh=0.38 still blocks clutter from spawning new IDs!
                track_feed_conf = min(conf_val, 0.15)
                outputs = self.model.track(
                    frame,
                    persist=True,
                    classes=[PERSON_CLASS_ID],
                    tracker=self.tracker,
                    conf=track_feed_conf,
                    iou=self.iou,
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )
                result.inference_time_ms = (time.perf_counter() - t0) * 1000.0

            detections: List[Detection] = []
            seen_ids = set()
            fh, fw = frame.shape[:2]
            min_w = max(16.0, fw * 0.014)
            min_h = max(20.0, fh * 0.028)
            res = outputs[0] if outputs and len(outputs) > 0 else None
            if res is not None and res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes
                if boxes.id is not None:
                    ids = boxes.id.cpu().numpy().astype(int)
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()

                    # Lightweight multi-class context check (backpack, handbag, suitcase, chair, laptop)
                    # cached every 12 frames — static items rarely teleport and this boosts live FPS!
                    if (frame_id - self._distractor_frame) >= 12:
                        self._distractor_frame = frame_id
                        fresh_d: List[Tuple[float, float, float, float, float]] = []
                        fresh_items: List[Tuple[int, Tuple[float, float, float, float], float]] = []
                        try:
                            with sem:
                                aux = self.model.predict(
                                    frame,
                                    classes=[24, 26, 28, 39, 41, 56, 57, 63, 67, 73],
                                    conf=0.38,
                                    iou=0.5,
                                    imgsz=min(self.image_size, 640),
                                    device=self.device,
                                    verbose=False,
                                )
                            if aux and aux[0].boxes is not None and len(aux[0].boxes) > 0:
                                axy = aux[0].boxes.xyxy.cpu().numpy()
                                acf = aux[0].boxes.conf.cpu().numpy()
                                acl = aux[0].boxes.cls.cpu().numpy().astype(int)
                                for ab, ac, ac_id in zip(axy, acf, acl):
                                    b4 = (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3]))
                                    # Only treat bags/luggage as person distractors — chairs/laptops/phones overlap real seated humans!
                                    if ac_id in {24, 26, 28}:
                                        fresh_d.append((*b4, float(ac)))
                                    if ac_id in {24, 26, 28, 39, 41, 56, 57, 63, 67, 73}:
                                        fresh_items.append((int(ac_id), b4, float(ac)))
                        except Exception:
                            pass
                        self._distractor_boxes = fresh_d
                        self._context_items = fresh_items

                    for track_id, box, cval in zip(ids, xyxy, confs):
                        tid = int(track_id)
                        cf = float(cval)
                        raw_bbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                        bw = raw_bbox[2] - raw_bbox[0]
                        bh = raw_bbox[3] - raw_bbox[1]
                        if bw < min_w or bh < min_h:
                            continue
                        # Reject only low-conf person boxes that heavily overlap a backpack/handbag/suitcase
                        if cf < 0.60 and any(
                            _iou(raw_bbox, db[:4]) > 0.50 and db[4] >= cf - 0.05
                            for db in self._distractor_boxes
                        ):
                            continue
                        seen_ids.add(tid)
                        x1, y1, x2, y2 = self._smooth_bbox(tid, raw_bbox)
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        detections.append(
                            Detection(
                                track_id=tid,
                                bbox=(x1, y1, x2, y2),
                                confidence=cf,
                                center=(cx, cy),
                                foot_point=(cx, y2),  # bottom-center foot point
                                camera_id=camera_id,
                                session_id=session_id,
                            )
                        )
            # Suppress split head/upper-body/overlapping duplicate detections (same person counted twice!)
            detections = self.deduplicate_detections(detections)

            # Prune smoothed cache for vanished tracks
            if len(self._smooth_boxes) > 200:
                for k in list(self._smooth_boxes.keys()):
                    if k not in seen_ids:
                        self._smooth_boxes.pop(k, None)

            result.detections = detections
            result.annotated_frame = res.plot() if (draw and res is not None) else frame.copy()

        except Exception as exc:  # pragma: no cover
            if self.device != "cpu":
                logger.warning("Inference error on %s (%s); falling back to cpu", self.device, exc)
                self.device = "cpu"
                self.image_size = min(self.image_size, 640)
            logger.error("Tracking failed for camera %s: %s", camera_id, exc)
            result.annotated_frame = frame.copy()

        return result

    def draw_overlay(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_boxes: bool = True,
        show_ids: bool = True,
        show_confidence: bool = True,
        show_trails: bool = True,
        show_dwell: bool = True,
        privacy_blur: bool = False,
        head_blur: bool = False,
        skeleton_only: bool = False,
        show_proximity: bool = False,
        proximity_pairs: Optional[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
        show_objects: bool = False,
        unattended_bags: Optional[List[dict]] = None,
        show_motion: bool = False,
        show_status: bool = True,
        motion_regions_norm: Optional[List[Tuple[float, float, float, float]]] = None,
        track_meta: Optional[Dict[int, dict]] = None,
        color_filter: Optional[str] = None,
        trails: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        dwell_times: Optional[Dict[int, float]] = None,
        tentative_detections: Optional[List[Detection]] = None,
        show_tentative: bool = False,
        highlight_track_id: Optional[int] = None,
        highlight_track_ids: Optional[set] = None,
        target_speed_px_s: float = 0.0,
        target_velocity: Optional[Tuple[float, float]] = None,
        target_velocities: Optional[Dict[int, Tuple[float, Tuple[float, float]]]] = None,
        focus_style: str = "overlays",
        non_target_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> np.ndarray:
        """Draw crisp, non-overlapping enterprise detection & scene intelligence overlays."""
        h, w = frame.shape[:2]
        out = frame.copy()

        # Fast uint8 Pixel-Accurate Silhouette Camera Focus Isolation (10x faster than float32!)
        if focus_style in {"spotlight", "cutout", "blur_others"} and detections:
            orig_frame = frame
            mask_u8 = self._build_target_alpha_mask(orig_frame, detections, non_target_bboxes)
            if mask_u8 is not None:
                if focus_style == "cutout":
                    out = np.full_like(orig_frame, (11, 9, 9))  # Obsidian #09090B BGR
                elif focus_style == "spotlight":
                    out = (orig_frame >> 2)  # Ultra-fast 25% dim shift (zero float32 alloc!)
                elif focus_style == "blur_others":
                    small = cv2.resize(orig_frame, (max(1, w // 2), max(1, h // 2)))
                    small = cv2.GaussianBlur(small, (23, 23), 12)
                    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                cv2.copyTo(orig_frame, mask_u8, out)
            else:
                if focus_style == "spotlight":
                    out = (orig_frame >> 2)
                elif focus_style == "cutout":
                    out = np.full_like(orig_frame, (11, 9, 9))
                for det in detections:
                    tx1, ty1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
                    tx2, ty2 = min(w, int(det.bbox[2])), min(h, int(det.bbox[3]))
                    if tx2 > tx1 and ty2 > ty1:
                        out[ty1:ty2, tx1:tx2] = orig_frame[ty1:ty2, tx1:tx2]

        # Optional privacy blur modes (applied BEFORE skeleton so lines remain crisp)
        if privacy_blur:
            for det in detections:
                x1, y1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
                x2, y2 = min(w, int(det.bbox[2])), min(h, int(det.bbox[3]))
                if x2 > x1 and y2 > y1:
                    out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (51, 51), 30)
        elif head_blur:
            for det in detections:
                meta = (track_meta or {}).get(det.track_id, {})
                hb = meta.get("head_box")
                if hb:
                    hx1, hy1, hx2, hy2 = hb
                else:
                    x1, y1, x2, y2 = det.bbox
                    bh = y2 - y1
                    hx1, hy1 = max(0, int(x1 + (x2 - x1) * 0.15)), max(0, int(y1))
                    hx2, hy2 = min(w, int(x2 - (x2 - x1) * 0.15)), min(h, int(y1 + bh * 0.28))
                if hx2 > hx1 and hy2 > hy1:
                    out[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(out[hy1:hy2, hx1:hx2], (45, 45), 25)

        # Real-time OpenCV motion regions overlay (true BGR emerald #10B981)
        if show_motion and motion_regions_norm:
            motion_layer = out.copy()
            for nx1, ny1, nx2, ny2 in motion_regions_norm:
                mx1, my1 = int(nx1 * w), int(ny1 * h)
                mx2, my2 = int(nx2 * w), int(ny2 * h)
                cv2.rectangle(motion_layer, (mx1, my1), (mx2, my2), (129, 185, 16), -1)
                cv2.rectangle(out, (mx1, my1), (mx2, my2), (129, 185, 16), 1, cv2.LINE_AA)
            cv2.addWeighted(motion_layer, 0.16, out, 0.84, 0, out)

        # Real-time sleek pose skeleton overlaid directly on live video (single shared glow copy!)
        if skeleton_only and detections:
            skel_glow = out.copy()
            any_skel = False
            for det in detections:
                meta = (track_meta or {}).get(det.track_id, {})
                kps = meta.get("kps") or []
                if kps:
                    any_skel = True
                    color = self._color_for_track(det.track_id)
                    _draw_skeleton(out, kps, color, bbox=det.bbox, glow_layer=skel_glow, frame_h=h)
            if any_skel:
                cv2.addWeighted(skel_glow, 0.16, out, 0.84, 0, out)

        # Optional debug overlay for rejected/tentative candidates
        if show_tentative and tentative_detections:
            for tdet in tentative_detections:
                tx1, ty1 = max(0, int(tdet.bbox[0])), max(0, int(tdet.bbox[1]))
                tx2, ty2 = min(w - 1, int(tdet.bbox[2])), min(h - 1, int(tdet.bbox[3]))
                cv2.rectangle(out, (tx1, ty1), (tx2, ty2), (148, 163, 184), 1, cv2.LINE_AA)
                cv2.putText(
                    out, f"pending #{tdet.track_id} {tdet.confidence:.0%}",
                    (tx1, max(16, ty1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 195, 215), 1, cv2.LINE_AA,
                )

        # Crowd proximity warning connector lines
        if show_proximity and proximity_pairs:
            for p1, p2 in proximity_pairs:
                cv2.line(out, p1, p2, (11, 158, 245), 2, cv2.LINE_AA)
                cv2.circle(out, p1, 5, (11, 158, 245), -1, cv2.LINE_AA)
                cv2.circle(out, p2, 5, (11, 158, 245), -1, cv2.LINE_AA)

        # Unattended bag highlights
        if show_objects and unattended_bags:
            for bag in unattended_bags:
                bx1, by1, bx2, by2 = [int(v) for v in bag["bbox"]]
                cv2.rectangle(out, (bx1, by1), (bx2, by2), (68, 68, 239), 2, cv2.LINE_AA)
                cv2.putText(
                    out, f"UNATTENDED {bag['label']} {int(bag['duration_seconds'])}s",
                    (bx1, max(18, by1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (68, 68, 239), 1, cv2.LINE_AA,
                )

        # Sleek anti-aliased tapered movement trails (only for active detections!)
        if show_trails and trails:
            active_ids = {d.track_id for d in detections}
            trail_layer = out.copy()
            for tid in active_ids:
                pts = trails.get(tid)
                if not pts or len(pts) < 3:
                    continue
                color = self._color_for_track(tid)
                n = len(pts)
                for i in range(1, n):
                    p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                    p2 = (int(pts[i][0]), int(pts[i][1]))
                    # Skip huge single-frame jumps (e.g., ID re-association glitches)
                    if abs(p2[0] - p1[0]) + abs(p2[1] - p1[1]) > 180:
                        continue
                    thickness = 1 if i < n * 0.5 else 2
                    cv2.line(trail_layer, p1, p2, color, thickness, cv2.LINE_AA)
            cv2.addWeighted(trail_layer, 0.55, out, 0.45, 0, out)

        # Ultra-subtle tinted fill inside bounding boxes (keeps live video natural & crisp)
        if show_boxes and detections:
            box_fill = out.copy()
            for det in detections:
                x1, y1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
                x2, y2 = min(w - 1, int(det.bbox[2])), min(h - 1, int(det.bbox[3]))
                color = self._color_for_track(det.track_id)
                cv2.rectangle(box_fill, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(box_fill, 0.02, out, 0.98, 0, out)

        # Corner-bracket bounding boxes
        for det in detections:
            if not show_boxes:
                continue
            x1, y1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
            x2, y2 = min(w - 1, int(det.bbox[2])), min(h - 1, int(det.bbox[3]))
            color = self._color_for_track(det.track_id)
            hi_set = highlight_track_ids if highlight_track_ids is not None else ({highlight_track_id} if highlight_track_id is not None else set())
            is_hi = det.track_id in hi_set
            stroke = 2 if is_hi else 1
            clen = max(10, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
            t = 3
            draw_color = (255, 255, 255) if is_hi else color
            # In silhouette focus modes, omit the full hard rectangle so the cutout silhouette shines!
            if focus_style not in {"spotlight", "cutout", "blur_others"}:
                cv2.rectangle(out, (x1, y1), (x2, y2), draw_color, stroke, cv2.LINE_AA)
                cv2.line(out, (x1, y1), (x1 + clen, y1), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x1, y1), (x1, y1 + clen), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x2, y1), (x2 - clen, y1), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x2, y1), (x2, y1 + clen), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x1, y2), (x1 + clen, y2), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x1, y2), (x1, y2 - clen), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x2, y2), (x2 - clen, y2), draw_color, t, cv2.LINE_AA)
                cv2.line(out, (x2, y2), (x2, y2 - clen), draw_color, t, cv2.LINE_AA)
            # Subtle foot anchor dot
            fx, fy = int(det.foot_point[0]), min(h - 2, int(det.foot_point[1]))
            cv2.circle(out, (fx, fy), 3, color, -1, cv2.LINE_AA)

            # Signal Amber (#F59E0B BGR) tactical lock-on brackets + live ground motion arrow
            if is_hi:
                amber_bgr = (11, 158, 245)  # True BGR for #F59E0B Signal Amber
                pad_o = 4
                ox1, oy1 = max(1, x1 - pad_o), max(1, y1 - pad_o)
                ox2, oy2 = min(w - 2, x2 + pad_o), min(h - 2, y2 + pad_o)
                oclen = max(12, min(28, (ox2 - ox1) // 4, (oy2 - oy1) // 4))
                cv2.line(out, (ox1, oy1), (ox1 + oclen, oy1), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox1, oy1), (ox1, oy1 + oclen), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox2, oy1), (ox2 - oclen, oy1), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox2, oy1), (ox2, oy1 + oclen), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox1, oy2), (ox1 + oclen, oy2), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox1, oy2), (ox1, oy2 - oclen), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox2, oy2), (ox2 - oclen, oy2), amber_bgr, 2, cv2.LINE_AA)
                cv2.line(out, (ox2, oy2), (ox2, oy2 - oclen), amber_bgr, 2, cv2.LINE_AA)
                # Subtle lock-on ring anchored at foot point (keeps face 100% clear!)
                cv2.circle(out, (fx, fy), 6, amber_bgr, 1, cv2.LINE_AA)
                # Velocity vector arrow ONLY when live speed > 22 px/s (never stale arrow when stationary!)
                t_spd, t_vel = target_speed_px_s, target_velocity
                if target_velocities and det.track_id in target_velocities:
                    t_spd, t_vel = target_velocities[det.track_id]
                if t_spd > 22.0 and t_vel is not None:
                    vx, vy = t_vel
                    norm = max(float(np.hypot(vx, vy)), 1.0)
                    alen = min(70.0, max(24.0, t_spd * 0.45))
                    tip = (
                        max(4, min(w - 4, int(fx + (vx / norm) * alen))),
                        max(4, min(h - 4, int(fy + (vy / norm) * alen))),
                    )
                    cv2.arrowedLine(out, (fx, fy), tip, amber_bgr, 2, tipLength=0.35)

        # Unified compact dark glass badges with collision avoidance!
        # Sort top-to-bottom so background people claim higher slots cleanly
        placed_badges: List[Tuple[int, int, int, int]] = []
        # Reserve compact top-left LIVE pill area so badges don't collide with it
        placed_badges.append((10, 10, min(w, 220), 42))
        badge_layer = out.copy()
        pending_text: List[Tuple[int, int, str, Tuple[int, int, int], int, int, int, int]] = []

        for det in sorted(detections, key=lambda d: d.bbox[1]):
            meta = (track_meta or {}).get(det.track_id, {})
            if color_filter and color_filter != "all" and meta.get("color") != color_filter:
                continue
            parts = []
            if show_ids:
                parts.append(f"#{det.track_id}")
            if show_confidence:
                parts.append(f"{det.confidence:.0%}")
            if show_status:
                posture = meta.get("posture")
                if posture in {"standing", "seated", "lying"}:
                    parts.append(posture.upper() if posture == "lying" else posture)
                mstate = meta.get("motion_state")
                if mstate in {"walking", "running"}:
                    parts.append(mstate)
                if meta.get("fall"):
                    parts.append("FALL")
                elif meta.get("hands_up"):
                    parts.append("HANDS-UP")
            carried = meta.get("carried") or []
            if carried and show_objects:
                parts.append(carried[0])
            if show_dwell and dwell_times and det.track_id in dwell_times:
                dsec = int(dwell_times[det.track_id])
                if dsec >= 60:
                    parts.append(f"{dsec // 60}m{dsec % 60:02d}s")
                else:
                    parts.append(f"{dsec}s")
            if not parts:
                continue

            # Pure ASCII separator (OpenCV Hershey fonts render UTF-8 middle-dot as '??')
            label = " | ".join(parts)
            font_scale = 0.48
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            bw = tw + 20
            bh = th + 12

            bx1 = max(2, min(w - bw - 2, int(det.bbox[0])))
            by1 = int(det.bbox[1]) - bh - 4
            if by1 < 4:
                by1 = max(4, int(det.bbox[1]) + 4)

            # Monotonic non-overlapping badge placement (prevents oscillation/stacking!)
            orig_rect = (bx1, by1, bx1 + bw, by1 + bh)
            rect = orig_rect
            if any(_rects_overlap(rect, p) for p in placed_badges):
                candidates: List[Tuple[int, int, int, int]] = []
                for step in range(1, 5):
                    uy = by1 - step * (bh + 4)
                    if uy >= 4:
                        candidates.append((bx1, uy, bx1 + bw, uy + bh))
                    dy_cand = by1 + step * (bh + 4)
                    if dy_cand + bh <= h - 4:
                        candidates.append((bx1, dy_cand, bx1 + bw, dy_cand + bh))
                below_y = min(h - bh - 4, int(det.bbox[3]) + 4)
                if below_y >= 4:
                    candidates.append((bx1, below_y, bx1 + bw, below_y + bh))
                for shift in (bw + 6, -(bw + 6)):
                    sx = max(2, min(w - bw - 2, bx1 + shift))
                    if sx != bx1:
                        candidates.append((sx, by1, sx + bw, by1 + bh))
                for cand in candidates:
                    if not any(_rects_overlap(cand, p) for p in placed_badges):
                        rect = cand
                        break

            placed_badges.append(rect)
            color = self._color_for_track(det.track_id)
            # True BGR for #141418 Obsidian Graphite card surface (24, 20, 20)
            _draw_rounded_rect(badge_layer, (rect[0], rect[1]), (rect[2], rect[3]), (24, 20, 20), radius=5, thickness=-1)
            pending_text.append((rect[0], rect[1], label, color, rect[2], rect[3], th, bw))

        if pending_text:
            cv2.addWeighted(badge_layer, 0.84, out, 0.16, 0, out)
            for rx1, ry1, label, color, rx2, ry2, th, _ in pending_text:
                # Crisp left accent strip + clean anti-aliased white label
                cv2.rectangle(out, (rx1 + 1, ry1 + 3), (rx1 + 4, ry2 - 3), color, -1)
                cv2.putText(
                    out, label, (rx1 + 10, ry1 + th + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (250, 250, 248), 1, cv2.LINE_AA,
                )

        return out

    @staticmethod
    def _color_for_track(track_id: int) -> Tuple[int, int, int]:
        """Consistent curated BGR color per anonymous tracking id."""
        return _TRACK_PALETTE[abs(int(track_id)) % len(_TRACK_PALETTE)]
