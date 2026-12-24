"""Per-camera capture and processing worker.

Each camera owns an independent processing lifecycle and isolated ByteTrack state:
  Capture -> Latest Frame Buffer -> Detection/Tracking -> Analytics -> Annotated Frame Buffer
"""

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.core.logging import get_logger
from app.services.action_narrator import ActionNarrator
from app.services.alert_service import AlertRule, AlertService
from app.services.clip_recorder import ClipRecorder
from app.services.counting_service import CountingService
from app.services.detection_service import DetectionService, FrameResult
from app.services.dwell_service import DwellService
from app.services.heatmap_service import HeatmapService
from app.services.hand_tracker import HandResult, HandTracker, draw_hands
from app.services.ergonomics_and_safety import (
    CollapseTimer,
    FatigueMonitor,
    HandInteractionEngine,
    RepetitionCounter,
    analyze_ergonomics,
    estimate_gaze_direction,
)
from app.services.open_vocab_service import (
    ClickSegmentTracker,
    OpenVocabDetector,
    run_sahi_tiled_person_detect,
)
from app.services.scene_intelligence import (
    LoiterTracker,
    MotionGuard,
    ObjectContextTracker,
    TamperDetector,
    compute_proximity_pairs,
    extract_clothing_color,
)
from app.services.spatial_analytics import (
    CameraHealthDiagnostics,
    HomographyCalibrator,
    OpticalFlowPanicDetector,
    QueueMetricsTracker,
    TailgateDetector,
    TrackGhostPredictor,
    WrongWayDetector,
)
from app.services.vlm_service import LocalVLMService
from app.services.zone_service import ZoneService

logger = get_logger(__name__)


@dataclass
class CameraMetrics:
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    inference_latency_ms: float = 0.0
    stream_fps: float = 0.0
    dropped_frames: int = 0
    reconnect_count: int = 0
    resolution: str = ""
    last_frame_at: float = 0.0
    cpu_percent: float = 0.0
    ram_mb: float = 0.0


@dataclass
class LineConfig:
    id: str
    name: str
    point_a: tuple  # normalized (x, y)
    point_b: tuple  # normalized (x, y)
    entry_side_label: str = "Entry"
    exit_side_label: str = "Exit"
    reversed: bool = False
    enabled: bool = True
    dead_zone: float = 0.02
    stability_frames: int = 3


@dataclass
class ZoneConfig:
    id: str
    name: str
    zone_type: str
    color: str = "#3B82F6"
    polygon: List[tuple] = None  # normalized [(x, y), ...]
    max_occupancy: Optional[int] = None
    max_dwell_time_seconds: Optional[int] = None
    alert_threshold: int = 1
    alert_cooldown_seconds: int = 60
    enabled: bool = True
    boundary_tolerance: float = 0.01

    def __post_init__(self):
        if self.polygon is None:
            self.polygon = []


def _torso_hsv_hist(frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Anonymous torso clothing color histogram (zero biometrics/facial data) for target re-acquisition."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    tx1 = max(0, int(x1 + bw * 0.22))
    tx2 = min(w, int(x2 - bw * 0.22))
    ty1 = max(0, int(y1 + bh * 0.25))
    ty2 = min(h, int(y1 + bh * 0.65))
    if tx2 - tx1 < 8 or ty2 - ty1 < 8:
        return None
    hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    try:
        h = hex_color.lstrip("#")
        if len(h) == 6:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)
    except Exception:
        pass
    return (246, 130, 59)  # default primary blue in BGR


class CameraWorker:
    """Single-camera processing pipeline running in its own dedicated thread."""

    def __init__(
        self,
        camera_id: str,
        source: str,
        device_index: Optional[int] = None,
        detection_service: Optional[DetectionService] = None,
        target_fps: int = 15,
        conf: float = 0.35,
        model_name: Optional[str] = None,
        on_event: Optional[Callable[[dict], None]] = None,
        resolution: Optional[str] = None,
        initial_entries: int = 0,
        initial_exits: int = 0,
    ):
        self.camera_id = camera_id
        self.source = source
        self.device_index = device_index
        # Dedicated isolated DetectionService per camera so ByteTrack never leaks across cameras
        self.detection_service = detection_service or DetectionService(
            model_name=model_name or settings.model_name,
            conf=conf,
        )
        self.target_fps = max(1, target_fps)
        self.conf = conf
        self.model_name = model_name or settings.model_name
        self.requested_resolution = resolution

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._paused = threading.Event()

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_annotated: Optional[np.ndarray] = None
        self._metrics = CameraMetrics()
        self._status = "stopped"
        self._frame_id = 0

        # Tracking state (anonymous, scoped to camera session)
        self._tracks: Dict[int, dict] = {}
        self._track_persist_ts: Dict[int, float] = {}
        self._session_id: Optional[str] = None
        self._session_start: Optional[float] = None
        self._track_expire_seconds = 15.0
        self._last_visible_count = 0

        # Anti-flicker / false-positive suppression controls (live tunable!)
        self.min_confirm_frames: int = 5
        self.pose_verify_enabled: bool = True
        self.show_tentative: bool = False
        self.highlight_track_id: Optional[int] = None
        self.tracked_ids: List[int] = []
        self.focus_only: bool = False
        self.focus_style: str = "spotlight"  # overlays | blur_others | spotlight | cutout
        self._target_states: Dict[int, dict] = {}
        self._last_non_target_bboxes: List[Tuple[float, float, float, float]] = []
        self._track_hits: Dict[int, int] = {}          # track_id -> consecutive/total frames seen
        self._confirmed_ids: set = set()               # track_ids promoted to confirmed
        self._visible_window: Deque[int] = deque(maxlen=7)  # rolling median smoothing window
        self._latest_tentative: List = []
        self._latest_confirmed: List = []
        self._latest_candidates_info: List[dict] = []

        # Per-session counters (seeded from DB on start so UI stays accurate across restarts)
        self.entries_count = initial_entries
        self.exits_count = initial_exits

        # Analytics services
        self.counting_service = CountingService()
        self.zone_service = ZoneService()
        self.dwell_service = DwellService()
        self.heatmap_service = HeatmapService()
        self.alert_service = AlertService()
        self.clip_recorder = ClipRecorder(max_seconds=10.0)
        self.tamper_detector = TamperDetector()
        self.motion_guard = MotionGuard()
        self.object_context = ObjectContextTracker(unattended_seconds=45.0)
        self.loiter_tracker = LoiterTracker(loiter_seconds=60.0)
        self.auto_clip_on_alert: bool = False  # Privacy default: disabled until user enables
        self.trails: Dict[int, List[Tuple[float, float]]] = {}
        self.zone_crowd_since: Dict[str, float] = {}
        self._track_meta: Dict[int, dict] = {}
        self._last_unattended: List[dict] = []
        self._last_proximity: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        self._last_alert_ts: Dict[str, float] = {}
        self._hands_up_streak: Dict[int, int] = {}
        self._fall_streak: Dict[int, int] = {}
        self._posture_window: Dict[int, Deque[str]] = {}
        self._zone_exit_times: Dict[str, Deque[float]] = {}

        # Dynamic config
        self.lines: List[LineConfig] = []
        self.zones: List[ZoneConfig] = []

        # Individual overlay toggles
        self.show_boxes = True
        self.show_ids = True
        self.show_confidence = True
        self.show_trails = True
        self.show_dwell = True
        self.show_zones = True
        self.show_lines = True
        self.show_heatmap = False
        self.privacy_blur = False
        self.head_blur = False
        self.skeleton_only = False
        self.show_proximity = False
        self.show_objects = True
        self.show_motion = False
        self.show_status = True
        self.show_hands = False
        self.hand_tracker = HandTracker(max_hands=4)
        self._last_hands: List[HandResult] = []
        # Advanced live intelligence modules (modular, zero-training, optional/throttled!)
        self.homography = HomographyCalibrator()
        self.tailgate_detector = TailgateDetector(window_seconds=1.5)
        self.wrong_way_detector = WrongWayDetector()
        self.optical_flow = OpticalFlowPanicDetector(check_interval=0.25)
        self.queue_metrics = QueueMetricsTracker()
        self.health_diag = CameraHealthDiagnostics(check_interval=1.0)
        self.ghost_predictor = TrackGhostPredictor(max_ghost_seconds=3.0)
        self.rep_counter = RepetitionCounter(mode="arm_wave")
        self.collapse_timer = CollapseTimer(confirm_seconds=5.0)
        self.hand_interaction = HandInteractionEngine()
        self.fatigue_monitor = FatigueMonitor(check_interval=0.14)
        self.open_vocab = OpenVocabDetector(check_interval=0.85)
        self.click_tracker = ClickSegmentTracker()
        self.vlm_service = LocalVLMService()
        self.action_narrator = ActionNarrator()
        self._last_narration: dict = {"actions": [], "feed": []}

        # Feature toggles (ALL heavy/opt-in modules stay OFF by default for max FPS & privacy)
        self.privacy_mode: str = "off"  # off | head_blur | full_blur | pixelate | silhouette
        self.show_flow: bool = False
        self.show_ergonomics: bool = False
        self.show_gaze: bool = False
        self.show_reps: bool = False
        self.show_ghost: bool = True
        self.sahi_boost: bool = False
        self.fatigue_enabled: bool = False
        self._last_ergo: Dict[int, dict] = {}
        self._last_gaze: Dict[int, dict] = {}
        self._last_collapse: Dict[int, dict] = {}
        self._last_open_vocab: List[dict] = []
        self._last_flow: dict = {"state": "calm", "avg_magnitude": 0.0, "peak_magnitude": 0.0, "chaos_score": 0.0, "vectors_norm": []}
        self._last_ghosts: list = []
        self._last_hand_reaches: List[dict] = []
        self._last_gesture_trigger: Optional[dict] = None
        self._sahi_last_ts: float = -10.0
        self._sahi_slots: Dict[int, Tuple[Tuple[float, float, float, float], float]] = {}
        self._next_sahi_id: int = 8501
        self._last_bev_people: List[dict] = []
        self._track_motion_state: Dict[int, dict] = {}
        self.color_filter: str = "all"
        self.motion_alert_threshold: float = 25.0  # percent of frame moving
        self._target_locked_at: Optional[float] = None
        self._target_last_seen: Optional[float] = None
        self._target_last_pos: Optional[Tuple[float, float]] = None
        self._target_speed_px_s: float = 0.0
        self._target_vel: Tuple[float, float] = (0.0, 0.0)
        self._target_status: str = "none"  # none | locked | lost
        self._target_lost_alerted: bool = False

        self.on_event = on_event
        self._last_emit = 0.0
        self._emit_interval = 0.35  # rate-limited metadata updates (~3 Hz)

    # ---------- lifecycle ----------

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Camera %s worker already running", self.camera_id)
            return True
        self._stop.clear()
        self._paused.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"cam-{self.camera_id[:8]}", daemon=True
        )
        self._thread.start()
        logger.info("Camera %s worker started", self.camera_id)
        return True

    def stop(self) -> None:
        self._stop.set()
        self._paused.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._release_capture()
        self._status = "stopped"
        self._session_id = None
        self._session_start = None
        logger.info("Camera %s worker stopped", self.camera_id)

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._paused.is_set()

    def status(self) -> str:
        return self._status

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:  # pragma: no cover
                logger.warning("Error releasing capture %s: %s", self.camera_id, exc)
        self._cap = None

    # ---------- configuration updates ----------

    def set_overlays(self, **flags) -> None:
        for k, v in flags.items():
            if hasattr(self, k):
                setattr(self, k, bool(v))

    def get_overlays(self) -> dict:
        return {
            "show_boxes": self.show_boxes,
            "show_ids": self.show_ids,
            "show_confidence": self.show_confidence,
            "show_trails": self.show_trails,
            "show_dwell": self.show_dwell,
            "show_zones": self.show_zones,
            "show_lines": self.show_lines,
            "show_heatmap": self.show_heatmap,
            "privacy_blur": self.privacy_blur,
            "head_blur": self.head_blur,
            "skeleton_only": self.skeleton_only,
            "show_proximity": self.show_proximity,
            "show_objects": self.show_objects,
            "show_motion": self.show_motion,
            "show_status": self.show_status,
            "show_hands": self.show_hands,
        }

    def get_tuning(self) -> dict:
        import os
        return {
            "confidence": round(float(self.conf), 2),
            "min_confirm_frames": int(self.min_confirm_frames),
            "pose_verify_enabled": bool(self.pose_verify_enabled),
            "show_tentative": bool(self.show_tentative),
            "highlight_track_id": self.highlight_track_id,
            "tracked_ids": list(self.tracked_ids),
            "focus_only": bool(self.focus_only),
            "focus_style": self.focus_style,
            "motion_alert_threshold": round(float(self.motion_alert_threshold), 1),
            "tracker": os.path.basename(self.detection_service.tracker),
            "auto_clip_on_alert": bool(self.auto_clip_on_alert),
            "color_filter": self.color_filter,
            "model_name": self.detection_service.model_name,
            "device": self.detection_service.device,
        }

    def set_tuning(
        self,
        confidence: Optional[float] = None,
        min_confirm_frames: Optional[int] = None,
        pose_verify_enabled: Optional[bool] = None,
        show_tentative: Optional[bool] = None,
        highlight_track_id: Optional[int] = -999,
        tracked_ids: Optional[List[int]] = None,
        focus_only: Optional[bool] = None,
        focus_style: Optional[str] = None,
        tracker: Optional[str] = None,
        auto_clip_on_alert: Optional[bool] = None,
        color_filter: Optional[str] = None,
        motion_alert_threshold: Optional[float] = None,
    ) -> dict:
        if confidence is not None:
            self.conf = max(0.15, min(0.95, float(confidence)))
            self.detection_service.conf = self.conf
        if min_confirm_frames is not None:
            self.min_confirm_frames = max(1, min(30, int(min_confirm_frames)))
        if pose_verify_enabled is not None:
            self.pose_verify_enabled = bool(pose_verify_enabled)
        if show_tentative is not None:
            self.show_tentative = bool(show_tentative)
        if tracked_ids is not None:
            clean_ids: List[int] = []
            for raw in tracked_ids:
                try:
                    tid = int(raw)
                    if tid not in clean_ids:
                        clean_ids.append(tid)
                except Exception:
                    continue
            now_t = time.time()
            self.tracked_ids = clean_ids
            self.highlight_track_id = clean_ids[0] if clean_ids else None
            # Keep existing target states, init new ones, prune removed ones
            for tid in list(self._target_states.keys()):
                if tid not in clean_ids:
                    self._target_states.pop(tid, None)
            for tid in clean_ids:
                if tid not in self._target_states:
                    self._target_states[tid] = {
                        "locked_at": now_t,
                        "last_seen": now_t,
                        "last_pos": None,
                        "speed_px_s": 0.0,
                        "vel": (0.0, 0.0),
                        "status": "locked",
                        "lost_alerted": False,
                    }
        elif highlight_track_id != -999:
            self.highlight_track_id = highlight_track_id
            if highlight_track_id is None:
                self.tracked_ids = []
                self._target_states.clear()
                self._target_locked_at = None
                self._target_last_seen = None
                self._target_last_pos = None
                self._target_speed_px_s = 0.0
                self._target_vel = (0.0, 0.0)
                self._target_status = "none"
                self._target_lost_alerted = False
            else:
                tid = int(highlight_track_id)
                now_t = time.time()
                self.tracked_ids = [tid]
                self._target_states = {
                    tid: {
                        "locked_at": now_t,
                        "last_seen": now_t,
                        "last_pos": None,
                        "speed_px_s": 0.0,
                        "vel": (0.0, 0.0),
                        "status": "locked",
                        "lost_alerted": False,
                    }
                }
                self._target_locked_at = now_t
                self._target_last_seen = now_t
                self._target_status = "locked"
                self._target_lost_alerted = False
        if focus_only is not None:
            self.focus_only = bool(focus_only)
        if focus_style in {"overlays", "blur_others", "spotlight", "cutout"}:
            self.focus_style = focus_style
        if motion_alert_threshold is not None:
            self.motion_alert_threshold = max(5.0, min(95.0, float(motion_alert_threshold)))
        if tracker in {"visiontrack_bytetrack.yaml", "visiontrack_botsort.yaml", "bytetrack.yaml", "botsort.yaml"}:
            self.detection_service.set_tracker(tracker)
            self._tracks.clear()
            self._track_hits.clear()
            self._confirmed_ids.clear()
            self._posture_window.clear()
            self.trails.clear()
        if auto_clip_on_alert is not None:
            self.auto_clip_on_alert = bool(auto_clip_on_alert)
        if color_filter is not None:
            self.color_filter = str(color_filter).lower()
        if tracked_ids is not None or highlight_track_id != -999 or focus_only is not None or focus_style is not None:
            self._emit_detection_update(time.time())
        return self.get_tuning()

    def _emit_cooldown_alert(self, key: str, alert_type: str, severity: str, message: str, now: float, cooldown: float = 45.0) -> None:
        last = self._last_alert_ts.get(key, 0.0)
        if now - last < cooldown:
            return
        self._last_alert_ts[key] = now
        if self.auto_clip_on_alert:
            self.clip_recorder.save_clip(self.camera_id, reason=alert_type)
        self._emit("alert_created", {
            "alert_type": alert_type,
            "severity": severity,
            "message": message,
            "timestamp": now,
        })

    def get_pending_candidates(self) -> List[dict]:
        with self._frame_lock:
            return list(self._latest_candidates_info)

    def get_zone_occupancy_snapshot(self) -> List[dict]:
        with self._frame_lock:
            zs = list(self.zones)
        now = time.time()
        out = []
        for z in zs:
            if not z.enabled:
                continue
            occ = self.zone_service.get_zone_occupancy(z.id)
            est_wait = None
            if z.zone_type == "queue" and occ > 0:
                exits = self._zone_exit_times.get(z.id)
                if exits:
                    recent = [t for t in exits if now - t < 300.0]
                    if len(recent) >= 2:
                        rate_per_sec = len(recent) / max(now - recent[0], 1.0)
                        est_wait = int(round(occ / max(rate_per_sec, 0.005)))
            out.append({
                "id": z.id,
                "name": z.name,
                "zone_type": z.zone_type,
                "color": z.color,
                "occupancy": occ,
                "max_occupancy": z.max_occupancy,
                "estimated_wait_seconds": est_wait,
            })
        return out

    def set_lines(self, lines: List[LineConfig]) -> None:
        with self._frame_lock:
            self.lines = list(lines)
            self.counting_service.clear()

    def set_zones(self, zones: List[ZoneConfig]) -> None:
        with self._frame_lock:
            self.zones = list(zones)
            self.zone_service.clear()
            for z in zones:
                if z.enabled:
                    self.zone_service.set_config(
                        z.id,
                        {
                            "polygon": z.polygon,
                            "boundary_tolerance": z.boundary_tolerance,
                            "name": z.name,
                            "zone_type": z.zone_type,
                            "max_occupancy": z.max_occupancy,
                            "max_dwell_time_seconds": z.max_dwell_time_seconds,
                            "alert_threshold": z.alert_threshold,
                            "alert_cooldown_seconds": z.alert_cooldown_seconds,
                        },
                    )
                    if z.max_occupancy is not None:
                        self.alert_service.add_rule(
                            AlertRule(
                                id=f"zone-crowd-{z.id}",
                                name=f"Crowd in {z.name}",
                                alert_type="crowd_threshold_exceeded",
                                severity="warning",
                                camera_id=self.camera_id,
                                zone_id=z.id,
                                threshold=float(z.max_occupancy),
                                duration_seconds=5.0,
                                cooldown_seconds=max(10, z.alert_cooldown_seconds),
                                enabled=True,
                            )
                        )

    # ---------- frame & state access ----------

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            if self._latest_annotated is not None:
                return self._latest_annotated.copy()
            return None

    def get_metrics(self) -> CameraMetrics:
        return self._metrics

    def get_tracks(self) -> List[dict]:
        with self._frame_lock:
            return [dict(t) for t in self._tracks.values()]

    def get_track(self, track_id: int) -> Optional[dict]:
        with self._frame_lock:
            t = self._tracks.get(track_id)
            if t is None:
                # Resolve re-acquired active_id so live target crop cards never 404!
                aid = self._target_states.get(track_id, {}).get("active_id")
                if aid is not None:
                    t = self._tracks.get(aid)
            return dict(t) if t else None

    def is_stale(self, threshold_seconds: float = 3.0) -> bool:
        if self._metrics.last_frame_at == 0.0:
            return True
        return (time.time() - self._metrics.last_frame_at) > threshold_seconds

    # ---------- main loop ----------

    def _run(self) -> None:
        self._status = "connecting"
        self._emit("camera_status", {"status": "connecting", "camera_id": self.camera_id})

        # Ensure isolated model loaded before starting capture
        try:
            self.detection_service.load()
        except Exception as exc:
            self._status = "error"
            self._emit(
                "camera_status",
                {"status": "error", "camera_id": self.camera_id, "message": f"Model load failed: {exc}"},
            )
            return

        self._open_capture()
        if self._cap is None or not self._cap.isOpened():
            self._status = "error"
            self._emit(
                "camera_status",
                {"status": "error", "camera_id": self.camera_id, "message": "Unable to open camera source"},
            )
            return

        self._start_new_session()
        frame_interval = 1.0 / max(self.target_fps, 1)
        last_process = 0.0
        fps_window_start = time.time()
        fps_window_frames = 0
        backoff = 1.0
        disconnect_time: Optional[float] = None

        while not self._stop.is_set():
            if self._paused.is_set():
                time.sleep(0.1)
                continue

            now = time.time()
            if now - last_process < frame_interval:
                time.sleep(0.005)
                continue

            ret, frame = self._read_frame()
            if not ret or frame is None:
                self._metrics.dropped_frames += 1
                if disconnect_time is None:
                    disconnect_time = now
                    self._status = "offline"
                    self._emit(
                        "camera_status",
                        {"status": "offline", "camera_id": self.camera_id, "session_id": self._session_id},
                    )
                self._status = "reconnecting"
                self._emit(
                    "camera_status",
                    {"status": "reconnecting", "camera_id": self.camera_id},
                )
                self._release_capture()
                # Exponential backoff capped at 30s, interruptible by stop
                if self._stop.wait(timeout=backoff):
                    break
                backoff = min(backoff * 2.0, 30.0)
                self._metrics.reconnect_count += 1
                self._open_capture()
                if self._cap is not None and self._cap.isOpened():
                    backoff = 1.0
                    # Start new tracking session after significant downtime (>10s)
                    if disconnect_time and (time.time() - disconnect_time) > 10.0:
                        self._tracks.clear()
                        self.trails.clear()
                        self._track_hits.clear()
                        self._confirmed_ids.clear()
                        self._visible_window.clear()
                        self.counting_service.clear()
                        self.zone_service.clear()
                        self.detection_service.reset_tracker()
                        self._start_new_session()
                    else:
                        self._status = "online"
                        self._emit(
                            "camera_status",
                            {"status": "online", "camera_id": self.camera_id, "session_id": self._session_id},
                        )
                    disconnect_time = None
                continue

            disconnect_time = None
            backoff = 1.0
            self._frame_id += 1
            last_process = now
            fps_window_frames += 1

            h, w = frame.shape[:2]
            self._metrics.resolution = f"{w}x{h}"
            self._metrics.last_frame_at = now

            # Wave 1: Pure OpenCV camera tamper check & MOG2 motion guard
            tamper = self.tamper_detector.update(frame, now)
            if tamper.tampered and tamper.reason:
                self._emit_cooldown_alert(
                    f"tamper-{tamper.reason}",
                    "camera_tamper",
                    "critical",
                    f"{tamper.reason} (blur={tamper.blur_score}, brightness={tamper.brightness})",
                    now,
                    cooldown=30.0,
                )
            self.motion_guard.update(frame)
            if self.motion_guard.is_ready() and self.motion_guard.motion_percent >= self.motion_alert_threshold:
                self._emit_cooldown_alert(
                    "high-motion",
                    "high_motion",
                    "warning",
                    f"High scene motion detected ({self.motion_guard.motion_percent:.1f}%)",
                    now,
                    cooldown=30.0,
                )

            with self._frame_lock:
                self._latest_frame = frame

            # Run detection & tracking with draw=False so overlay toggles work cleanly
            result = self.detection_service.track_frame(
                frame,
                camera_id=self.camera_id,
                session_id=self._session_id or "",
                frame_id=self._frame_id,
                timestamp=now,
                conf=self.conf,
                draw=False,
            )

            self._metrics.inference_latency_ms = round(result.inference_time_ms, 2)
            self._metrics.inference_fps = round(
                1000.0 / max(result.inference_time_ms, 1.0), 2
            )

            # Measured wall-clock FPS over a 1s sliding window
            win_elapsed = now - fps_window_start
            if win_elapsed >= 1.0:
                measured = fps_window_frames / win_elapsed
                self._metrics.capture_fps = round(measured, 2)
                self._metrics.stream_fps = round(measured, 2)
                fps_window_start = now
                fps_window_frames = 0

            # Full-frame pose pass (yolov8s-pose @ 640): verifies humans, extracts posture/skeleton,
            # AND recovers dark/slumped/corner humans missed by YOLO detector!
            full_poses: Dict[int, dict] = {}
            all_dets = list(result.detections)
            if self.pose_verify_enabled or self.skeleton_only or self.head_blur:
                p_age = 0.14 if self.skeleton_only else (0.20 if self.head_blur else 0.45)
                full_poses = self.detection_service.analyze_full_frame_poses(
                    frame, all_dets, now, max_age=p_age
                )
                fused_dets, fused_poses = self.detection_service.fuse_missed_pose_detections(
                    all_dets, self.camera_id, self._session_id or "", h, now, min_conf=0.50
                )
                if fused_dets:
                    all_dets.extend(fused_dets)
                    full_poses.update(fused_poses)
            # Final unified dedup pass: guarantees zero duplicate face/arm/body or YOLO+Pose pairs!
            all_dets = self.detection_service.deduplicate_detections(all_dets, prefer_ids=self._confirmed_ids)

            # Precompute active ignore zone polygons (normalized) so detections whose CENTER
            # sits inside a user-drawn ignore mask (e.g. a Zoom/Meet monitor!) are truly excluded
            # from counts, boxes, and Confirmed Tracks!
            with self._frame_lock:
                _ignore_polys: List[Tuple[np.ndarray, float]] = []
                for _z in self.zones:
                    if _z.enabled and _z.zone_type == "ignore" and len(_z.polygon) >= 3:
                        _pts = np.array(_z.polygon, dtype=np.float32)
                        _area = float(cv2.contourArea(_pts))
                        if _area > 1e-4:
                            _ignore_polys.append((_pts, _area))

            # Confirmation gate + ignore-zone exclusion + MOG2 static-object guard + Pose verification
            confirmed_dets = []
            tentative_dets = []
            candidates_info = []
            track_meta: Dict[int, dict] = {}
            for det in all_dets:
                tid = det.track_id
                hits = self._track_hits.get(tid, 0) + 1
                self._track_hits[tid] = hits

                nx1, ny1 = max(0.0, det.bbox[0] / max(w, 1)), max(0.0, det.bbox[1] / max(h, 1))
                nx2, ny2 = min(1.0, det.bbox[2] / max(w, 1)), min(1.0, det.bbox[3] / max(h, 1))

                # Respect user-drawn Ignore Masks (e.g. video call faces on a monitor screen!)
                # without hiding a large real foreground person leaning across the edge.
                if _ignore_polys:
                    dcx, dcy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
                    d_area = max(0.0, (nx2 - nx1) * (ny2 - ny1))
                    if any(
                        d_area <= z_area * 1.6 and cv2.pointPolygonTest(z_poly, (dcx, dcy), False) >= 0
                        for z_poly, z_area in _ignore_polys
                    ):
                        self._confirmed_ids.discard(tid)
                        continue

                bh_det = det.bbox[3] - det.bbox[1]
                is_edge_det = det.bbox[0] <= w * 0.03 or det.bbox[2] >= w * 0.97
                pose_info = full_poses.get(tid) or self.detection_service.get_pose_attrs(tid)
                pose_says_human = bool(pose_info and pose_info.get("is_human"))

                # MOG2 check: only reject low-conf unverified large static blobs (never still seated/corner humans!)
                is_static_ghost = (
                    det.confidence < 0.46
                    and bh_det > h * 0.14
                    and not pose_says_human
                    and not (is_edge_det and det.confidence >= 0.36)
                    and self.motion_guard.is_ready()
                    and self.motion_guard.motion_ratio(det.bbox, w, h) < 0.008
                    and tid not in self._confirmed_ids
                )
                is_human = True
                # Pose rejection only drops very low-conf detections where Pose actually ran & rejected them —
                # never hard-reject a partially occluded person behind a monitor (#101 at 50%!) or corner person.
                if (
                    self.pose_verify_enabled
                    and det.confidence < 0.44
                    and bh_det > h * 0.14
                    and not is_edge_det
                    and pose_info is not None
                    and not pose_says_human
                ):
                    is_human = False

                if is_static_ghost or not is_human:
                    self._confirmed_ids.discard(tid)
                    tentative_dets.append(det)
                    candidates_info.append({
                        "track_id": tid,
                        "confidence": round(det.confidence, 2),
                        "reason": "static_object" if is_static_ghost else "pose_rejected",
                        "bbox_norm": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                    })
                    continue

                if tid in self._confirmed_ids:
                    # Keep confirmed tracks locked through brief dips, but drop lingering 15-21% split ghosts
                    min_keep_conf = 0.22 if is_edge_det else 0.28
                    if det.confidence < min_keep_conf:
                        continue
                    confirmed_dets.append(det)
                else:
                    # Brand-new tracks must still meet the user's Confidence slider (no clutter!)
                    # while already-confirmed tracks stay locked via ByteTrack's 0.15 second stage.
                    if det.confidence < self.conf:
                        tentative_dets.append(det)
                        candidates_info.append({
                            "track_id": tid,
                            "confidence": round(det.confidence, 2),
                            "reason": f"below_conf ({det.confidence:.0%}<{self.conf:.0%})",
                            "bbox_norm": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                        })
                        continue
                    req = 2 if (det.confidence >= 0.78 or (pose_says_human and det.confidence >= 0.38)) else self.min_confirm_frames
                    if hits >= req:
                        self._confirmed_ids.add(tid)
                        confirmed_dets.append(det)
                    else:
                        tentative_dets.append(det)
                        candidates_info.append({
                            "track_id": tid,
                            "confidence": round(det.confidence, 2),
                            "reason": f"pending ({hits}/{req})",
                            "bbox_norm": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                        })

                # Anonymous clothing color + pose attributes
                prev_m = self._track_meta.get(tid, {})
                color_tag = prev_m.get("color")
                if not color_tag or (self._frame_id % 15 == 0):
                    color_tag = extract_clothing_color(frame, det.bbox)
                raw_posture = pose_info["posture"] if pose_info else prev_m.get("posture", "unknown")

                # Posture hysteresis: never let brief 'unknown' occlusion wipe an established seated/standing state!
                pw = self._posture_window.setdefault(tid, deque(maxlen=12))
                if raw_posture != "unknown" or prev_m.get("posture", "unknown") == "unknown":
                    pw.append(raw_posture)
                cur_stable = prev_m.get("posture", "unknown")
                if pw:
                    counts: Dict[str, int] = {}
                    for pv in pw:
                        counts[pv] = counts.get(pv, 0) + 1
                    winner, winner_n = max(counts.items(), key=lambda kv: kv[1])
                else:
                    winner, winner_n = cur_stable, 0
                if winner == "lying" and winner_n >= 5:
                    stable_posture = "lying"
                elif cur_stable in {"standing", "seated"} and winner != cur_stable:
                    if winner == "unknown":
                        stable_posture = cur_stable
                    else:
                        need = max(7, int(len(pw) * 0.60))
                        stable_posture = winner if winner_n >= need else cur_stable
                else:
                    stable_posture = winner

                # Stable anchor-consistent velocity (no teleport spikes when pose toggles on/off!)
                pkps = (pose_info or {}).get("kps") or []
                if len(pkps) >= 7 and pkps[5][2] > 0.50 and pkps[6][2] > 0.50:
                    anchor_x = (pkps[5][0] + pkps[6][0]) * 0.5
                    anchor_y = (pkps[5][1] + pkps[6][1]) * 0.5
                    anchor_kind = "shoulders"
                else:
                    anchor_x, anchor_y = det.center
                    anchor_kind = "center"

                bh_safe = max(det.bbox[3] - det.bbox[1], 40.0)
                is_closeup = bh_safe >= h * 0.45 and det.bbox[3] >= h * 0.90
                ms = self._track_motion_state.get(tid)
                if ms is not None and ms.get("kind") == anchor_kind:
                    dt_m = now - ms["ts"]
                    if dt_m >= 0.08:
                        vx_raw = (anchor_x - ms["cx"]) / dt_m
                        vy_raw = (anchor_y - ms["cy"]) / dt_m
                        inst_v = math.hypot(vx_raw, vy_raw)
                        # Reject extreme single-frame outliers (bbox swaps / re-ID glitches)
                        if inst_v > bh_safe * 2.5:
                            spd_m = ms["spd"] * 0.5
                            vel_m = (0.0, 0.0)
                        else:
                            deadband = max(18.0, bh_safe * (0.14 if (is_closeup or stable_posture == "seated") else 0.08))
                            if inst_v < deadband:
                                spd_m = ms["spd"] * 0.35
                                vel_m = (0.0, 0.0)
                            else:
                                spd_m = 0.28 * inst_v + 0.72 * ms["spd"]
                                vel_m = (
                                    0.28 * vx_raw + 0.72 * ms.get("vel", (0.0, 0.0))[0],
                                    0.28 * vy_raw + 0.72 * ms.get("vel", (0.0, 0.0))[1],
                                )
                    else:
                        spd_m = ms["spd"]
                        vel_m = ms.get("vel", (0.0, 0.0))
                    # Track ~1s net displacement so swaying in place never reads as Walking/Running!
                    orig_x, orig_y, orig_ts = ms.get("ox", anchor_x), ms.get("oy", anchor_y), ms.get("ots", now)
                    if (now - orig_ts) > 1.2:
                        orig_x, orig_y, orig_ts = anchor_x, anchor_y, now
                    net_disp = math.hypot(anchor_x - orig_x, anchor_y - orig_y)
                else:
                    # First sample or anchor source switched -> cleanly reset without a fake velocity spike
                    spd_m = 0.0
                    vel_m = (0.0, 0.0)
                    orig_x, orig_y, orig_ts = anchor_x, anchor_y, now
                    net_disp = 0.0

                self._track_motion_state[tid] = {
                    "cx": anchor_x, "cy": anchor_y, "ts": now, "spd": spd_m,
                    "vel": vel_m, "kind": anchor_kind,
                    "ox": orig_x, "oy": orig_y, "ots": orig_ts,
                }
                norm_spd = spd_m / bh_safe  # body heights per second
                min_disp_walk = bh_safe * (0.20 if (is_closeup or stable_posture == "seated") else 0.10)
                if stable_posture == "seated" or is_closeup:
                    if norm_spd >= 0.45 and net_disp >= min_disp_walk:
                        motion_state = "walking"
                    else:
                        motion_state = "still"
                else:
                    if norm_spd >= 0.75 and net_disp >= min_disp_walk:
                        motion_state = "running"
                    elif norm_spd >= 0.22 and net_disp >= min_disp_walk:
                        motion_state = "walking"
                    else:
                        motion_state = "still"
                if motion_state == "still":
                    spd_m = 0.0 if spd_m < 18.0 else spd_m * 0.5
                    vel_m = (0.0, 0.0)
                meta = {
                    "color": color_tag,
                    "posture": stable_posture,
                    "motion_state": motion_state,
                    "speed_px_s": round(spd_m, 1),
                    "vel": vel_m,
                    "hands_up": bool(pose_info["hands_up"]) if pose_info else False,
                    "fall": bool(pose_info["fall"]) if pose_info else False,
                    "kps": pose_info["kps"] if pose_info else prev_m.get("kps", []),
                    "head_box": pose_info["head_box"] if pose_info else prev_m.get("head_box"),
                    "carried": prev_m.get("carried", []),
                }
                track_meta[tid] = meta
                if tid in self._confirmed_ids:
                    if meta["fall"]:
                        self._fall_streak[tid] = self._fall_streak.get(tid, 0) + 1
                        if self._fall_streak[tid] >= 6:
                            self._emit_cooldown_alert(
                                f"fall-{tid}", "fall_detected", "critical",
                                f"Possible fall detected (Person #{tid})", now, cooldown=30.0,
                            )
                    else:
                        self._fall_streak.pop(tid, None)

                    if meta["hands_up"]:
                        self._hands_up_streak[tid] = self._hands_up_streak.get(tid, 0) + 1
                        if self._hands_up_streak[tid] >= 8:
                            self._emit_cooldown_alert(
                                f"sos-{tid}", "hands_up_sos", "warning",
                                f"Hands-up gesture detected (Person #{tid})", now, cooldown=30.0,
                            )
                    else:
                        self._hands_up_streak.pop(tid, None)
                    loiter_s = self.loiter_tracker.update(tid, det.foot_point, w, h, now)
                    if loiter_s >= self.loiter_tracker.loiter_seconds and meta["posture"] == "standing":
                        self._emit_cooldown_alert(
                            f"loiter-{tid}", "loitering", "information",
                            f"Person #{tid} loitering ({int(loiter_s)}s)", now, cooldown=90.0,
                        )

            # Wave 3: Carried items & unattended bags (zero extra YOLO inference!)
            carried_map, unattended_bags = self.object_context.evaluate(
                self.detection_service.get_context_items(), confirmed_dets, w, h, now
            )
            for tid, labels in carried_map.items():
                if tid in track_meta:
                    track_meta[tid]["carried"] = labels
            for bag in unattended_bags:
                self._emit_cooldown_alert(
                    f"bag-{bag['label']}", "unattended_object", "warning",
                    f"Unattended {bag['label']} ({int(bag['duration_seconds'])}s)", now, cooldown=60.0,
                )

            self._last_unattended = unattended_bags
            self._last_proximity = compute_proximity_pairs(confirmed_dets, w, h) if self.show_proximity else []
            self._track_meta = track_meta
            self._latest_confirmed = confirmed_dets
            self._latest_tentative = tentative_dets

            # Update ALL locked targets with anonymous appearance + proximity re-acquisition!
            det_by_id = {d.track_id: d for d in confirmed_dets}
            claimed_active_ids = set()
            # Pass 1: direct active_id match
            for tid in list(self.tracked_ids):
                st = self._target_states.setdefault(tid, {
                    "active_id": tid, "locked_at": now, "last_seen": now, "last_pos": None,
                    "last_area": 0.0, "sig_hist": None, "speed_px_s": 0.0, "vel": (0.0, 0.0),
                    "status": "locked", "lost_alerted": False,
                })
                aid = st.get("active_id", tid)
                if aid in det_by_id:
                    claimed_active_ids.add(aid)

            # Pass 2: strictly re-acquire missing target(s) — NEVER hijack another locked person!
            from app.services.detection_service import _iou as _box_iou

            claimed_bboxes = [det_by_id[a].bbox for a in claimed_active_ids if a in det_by_id]
            for tid in list(self.tracked_ids):
                st = self._target_states[tid]
                aid = st.get("active_id", tid)
                if aid in det_by_id:
                    continue
                if st.get("last_pos") is None or st.get("last_seen") is None:
                    continue
                if (now - st["last_seen"]) < 0.8:
                    continue
                lx, ly = st["last_pos"]
                larea = max(st.get("last_area", 0.0), 1.0)
                lhist = st.get("sig_hist")
                best_cand = None
                best_score = -1.0
                for cand in confirmed_dets:
                    if cand.track_id in claimed_active_ids:
                        continue
                    # Reject weak/split ghost boxes (like #286 | 30%)!
                    if cand.confidence < 0.48:
                        continue
                    # Reject candidates overlapping another already-locked target (stops #286 jumping on #1!)
                    if any(_box_iou(cand.bbox, cb) >= 0.30 for cb in claimed_bboxes):
                        continue
                    dist = math.hypot(cand.center[0] - lx, cand.center[1] - ly)
                    if dist > w * 0.28:
                        continue
                    carea = max((cand.bbox[2] - cand.bbox[0]) * (cand.bbox[3] - cand.bbox[1]), 1.0)
                    ratio = carea / larea
                    if ratio < 0.45 or ratio > 2.2:
                        continue
                    if lhist is not None:
                        chist = _torso_hsv_hist(frame, cand.bbox)
                        if chist is None:
                            continue
                        sim = float(cv2.compareHist(lhist, chist, cv2.HISTCMP_CORREL))
                        if sim < 0.65:
                            continue
                        score = sim - (dist / max(w, 1)) * 0.4
                    else:
                        score = 1.0 - (dist / max(w, 1))
                    if score > best_score:
                        best_score = score
                        best_cand = cand
                if best_cand is not None:
                    st["active_id"] = best_cand.track_id
                    claimed_active_ids.add(best_cand.track_id)
                    claimed_bboxes.append(best_cand.bbox)
                    logger.info("Target #%d re-acquired on track #%d (score=%.2f)", tid, best_cand.track_id, best_score)

            # Pass 3: update motion state & lost status
            active_target_ids = set()
            for tid in list(self.tracked_ids):
                st = self._target_states[tid]
                aid = st.get("active_id", tid)
                tgt = det_by_id.get(aid)
                if tgt is not None:
                    active_target_ids.add(aid)
                    # Reuse the exact spike-filtered, anchor-consistent velocity from _track_motion_state
                    # so Target card, overlay badge, and amber arrow ALWAYS agree identically!
                    tm = track_meta.get(aid, {})
                    m_info = self._track_motion_state.get(aid)
                    cx, cy = (m_info["cx"], m_info["cy"]) if m_info else tgt.center
                    if tm.get("motion_state") in {"walking", "running"}:
                        st["speed_px_s"] = round(float(tm.get("speed_px_s", 0.0)), 1)
                        st["vel"] = tuple(tm.get("vel", (0.0, 0.0)))
                    else:
                        st["speed_px_s"] = 0.0
                        st["vel"] = (0.0, 0.0)
                    st["last_pos"] = (cx, cy)
                    st["last_area"] = max((tgt.bbox[2] - tgt.bbox[0]) * (tgt.bbox[3] - tgt.bbox[1]), 1.0)
                    if st.get("sig_hist") is None or self._frame_id % 10 == 0:
                        hist = _torso_hsv_hist(frame, tgt.bbox)
                        if hist is not None:
                            st["sig_hist"] = hist
                    st["last_seen"] = now
                    st["status"] = "locked"
                    st["lost_alerted"] = False
                elif st["last_seen"] is not None and (now - st["last_seen"]) > 5.0:
                    st["status"] = "lost"
                    st["speed_px_s"] = 0.0
                    st["vel"] = (0.0, 0.0)
                    if not st["lost_alerted"]:
                        st["lost_alerted"] = True
                        self._emit_cooldown_alert(
                            f"target-lost-{tid}",
                            "target_lost",
                            "warning",
                            f"Locked target Person #{tid} lost from view",
                            now,
                            cooldown=15.0,
                        )
            # Keep single-target legacy attributes synced to primary target
            if self.tracked_ids and self.tracked_ids[0] in self._target_states:
                p0 = self._target_states[self.tracked_ids[0]]
                self._target_speed_px_s = p0["speed_px_s"]
                self._target_vel = p0["vel"]
                self._target_status = p0["status"]
                self._target_locked_at = p0["locked_at"]
            else:
                self._target_speed_px_s = 0.0
                self._target_vel = (0.0, 0.0)
                self._target_status = "none"

            # Focus / Isolate mode: ONLY display & monitor selected target(s) using live active_id!
            focus_active = bool(self.focus_only and self.tracked_ids)
            tracked_set = active_target_ids if active_target_ids else set(self.tracked_ids)
            display_dets = [d for d in confirmed_dets if d.track_id in tracked_set] if focus_active else confirmed_dets
            self._last_non_target_bboxes = [d.bbox for d in confirmed_dets if d.track_id not in tracked_set] if focus_active else []
            display_tentative = [] if focus_active else tentative_dets
            if focus_active:
                self._last_proximity = []
                self._last_unattended = []

            with self._frame_lock:
                self._latest_candidates_info = candidates_info

            # Smooth displayed count using a 7-frame rolling median (~0.5s) to kill 1-frame flicker
            self._visible_window.append(len(confirmed_dets))
            sorted_w = sorted(self._visible_window)
            self._last_visible_count = sorted_w[len(sorted_w) // 2]

            filtered_result = FrameResult(
                camera_id=result.camera_id,
                session_id=result.session_id,
                frame_id=result.frame_id,
                timestamp=result.timestamp,
                detections=display_dets if focus_active else confirmed_dets,
                annotated_frame=result.annotated_frame,
                inference_time_ms=result.inference_time_ms,
                capture_fps=result.capture_fps,
                dropped=result.dropped,
            )

            self._process_detections(
                FrameResult(
                    camera_id=result.camera_id,
                    session_id=result.session_id,
                    frame_id=result.frame_id,
                    timestamp=result.timestamp,
                    detections=confirmed_dets,
                    annotated_frame=result.annotated_frame,
                    inference_time_ms=result.inference_time_ms,
                    capture_fps=result.capture_fps,
                    dropped=result.dropped,
                ),
                now,
                w,
                h,
            )

            # Optional SAHI-style tiled inference boost for tiny/distant corner people (stable IoU IDs!)
            if self.sahi_boost and (now - self._sahi_last_ts) >= 0.7 and self.detection_service.model is not None:
                self._sahi_last_ts = now
                for sid in list(self._sahi_slots.keys()):
                    if (now - self._sahi_slots[sid][1]) > 3.0:
                        self._sahi_slots.pop(sid, None)
                try:
                    tiled = run_sahi_tiled_person_detect(
                        self.detection_service.model, frame, conf=max(0.28, self.conf - 0.05),
                        device=self.detection_service.device, tile_size=640, overlap=0.22,
                    )
                    from app.services.detection_service import Detection as _Det, _iou as _sahi_iou, _containment as _sahi_cont
                    used_sahi = set()
                    for sbox, sconf in tiled:
                        if any(_sahi_iou(sbox, d.bbox) >= 0.28 or _sahi_cont(sbox, d.bbox) >= 0.55 for d in all_dets):
                            continue
                        best_sid, best_i = None, 0.22
                        for sid, (pbox, _) in self._sahi_slots.items():
                            if sid in used_sahi:
                                continue
                            sc = _sahi_iou(sbox, pbox)
                            if sc > best_i:
                                best_i, best_sid = sc, sid
                        if best_sid is None:
                            best_sid = self._next_sahi_id
                            self._next_sahi_id = 8501 if self._next_sahi_id >= 8990 else self._next_sahi_id + 1
                        used_sahi.add(best_sid)
                        self._sahi_slots[best_sid] = (sbox, now)
                        scx, scy = (sbox[0] + sbox[2]) * 0.5, (sbox[1] + sbox[3]) * 0.5
                        all_dets.append(_Det(
                            track_id=best_sid, bbox=sbox, confidence=sconf,
                            center=(scx, scy), foot_point=(scx, sbox[3]),
                            camera_id=self.camera_id, session_id=self._session_id or "",
                        ))
                except Exception as exc:
                    logger.debug("SAHI tiled boost skipped: %s", exc)

            # Real-time 21-point hand / palm / finger detection & English Hand Sign Translator
            if self.show_hands:
                self._last_hands = self.hand_tracker.detect(frame, now, max_age=0.06)
                reaches, trigger = self.hand_interaction.evaluate(self._last_hands, self.zones, w, h, now)
                self._last_hand_reaches = reaches
                if trigger:
                    self._last_gesture_trigger = trigger
                    if trigger["action"] == "toggle_focus" and self.tracked_ids:
                        self.focus_only = not self.focus_only
                    elif trigger["action"] == "snapshot":
                        self.clip_recorder.save_clip(self.camera_id, reason="gesture_palm")
                    self._emit("gesture_trigger", trigger)
            else:
                self._last_hands = []
                self._last_hand_reaches = []

            # Camera health diagnostics (~1 Hz, ~0.3 ms) & optional Farneback Optical Flow (~4 Hz)
            self.health_diag.update(frame, now)
            if self.show_flow:
                self._last_flow = self.optical_flow.update(frame, now)
                if self._last_flow.get("state") == "panic":
                    self._emit_cooldown_alert(
                        "optical-flow-panic", "crowd_panic", "critical",
                        f"Sudden crowd surge / chaotic motion detected (peak {self._last_flow['peak_magnitude']})",
                        now, cooldown=20.0,
                    )

            # Zero-shot YOLO-World prompt detection (throttled ~0.85s, zero impact when prompts empty)
            if self.open_vocab.prompts:
                self._last_open_vocab = self.open_vocab.detect(frame, now, device=self.detection_service.device)
            else:
                self._last_open_vocab = []

            # Click-to-track-anything mask update
            if self.click_tracker.active:
                self.click_tracker.update(frame, now)

            # Opt-in RAM-only Fatigue / Attention check (MediaPipe Face Mesh, OFF by default)
            if self.fatigue_enabled:
                self.fatigue_monitor.update(frame, now)

            # Ergonomics, Gaze cone, Rep counter, Collapse timer & Cross-occlusion ghost prediction
            ergo_map: Dict[int, dict] = {}
            gaze_map: Dict[int, dict] = {}
            collapse_map: Dict[int, dict] = {}
            active_conf_ids = set()
            for det in confirmed_dets:
                tid = det.track_id
                active_conf_ids.add(tid)
                self.ghost_predictor.observe(tid, det.center, det.bbox, now)
                pinfo = self.detection_service.get_pose_attrs(tid) or {}
                kps = pinfo.get("kps") or []
                if kps:
                    if self.show_ergonomics:
                        er = analyze_ergonomics(kps, det.bbox)
                        if er:
                            ergo_map[tid] = er
                    if self.show_gaze:
                        gz = estimate_gaze_direction(kps)
                        if gz:
                            gaze_map[tid] = gz
                    if self.show_reps:
                        self.rep_counter.update(tid, kps)
                posture_val = self._track_meta.get(tid, {}).get("posture", "unknown")
                ct = self.collapse_timer.update(tid, posture_val, det.center, h, now)
                collapse_map[tid] = ct
                if ct.get("confirmed_fall"):
                    self._emit_cooldown_alert(
                        f"collapse-{tid}", "confirmed_fall", "critical",
                        f"Person #{tid} immobile on ground for {ct['down_seconds']}s",
                        now, cooldown=45.0,
                    )
            self._last_ergo = ergo_map
            self._last_gaze = gaze_map
            self._last_collapse = collapse_map
            self._last_ghosts = (
                self.ghost_predictor.predict_missing(active_conf_ids, self.tracked_ids, w, h, now)
                if self.show_ghost
                else []
            )

            # Smart Queue Metrics for any zone of type 'queue'
            q_members: Dict[str, List[int]] = {}
            for z in self.zones:
                if z.enabled and z.zone_type == "queue":
                    q_members[z.id] = [
                        d.track_id for d in confirmed_dets
                        if self.zone_service.get_dwell(z.id, d.track_id) is not None
                    ]
            self.queue_metrics.update(q_members, now)

            # Live plain-English Body Action & Scene Narrator (zero extra model!)
            # Combines posture transitions, chair/laptop/phone/cup context, door heading, poses & hand signs
            self._last_narration = self.action_narrator.update(
                detections=confirmed_dets,
                track_meta=self._track_meta,
                pose_attrs_fn=self.detection_service.get_pose_attrs,
                context_items=self.detection_service.get_context_items(),
                lines=self.lines,
                hands=self._last_hands,
                width=w,
                height=h,
                now=now,
            )

            # Thread-safe BEV & real-world speed snapshot (computed strictly on worker thread!)
            bev_snap = []
            for d in confirmed_dets:
                nx, ny = d.foot_point[0] / max(w, 1), d.foot_point[1] / max(h, 1)
                bx, by = self.homography.to_bev_norm(nx, ny)
                px_spd = self._target_states.get(d.track_id, {}).get("speed_px_s", 0.0)
                mps, kmh, spd_src = self.homography.update_speed_ms(d.track_id, nx, ny, px_spd, now)
                bev_snap.append({
                    "track_id": d.track_id,
                    "bev_x": bx,
                    "bev_y": by,
                    "posture": self._track_meta.get(d.track_id, {}).get("posture", "unknown"),
                    "speed_mps": mps,
                    "speed_kmh": kmh,
                    "speed_source": spd_src,
                    "ergonomics": ergo_map.get(d.track_id),
                    "gaze": gaze_map.get(d.track_id, {}).get("direction"),
                    "reps": self.rep_counter.counts.get(d.track_id, 0),
                    "collapse": collapse_map.get(d.track_id),
                    "locked": d.track_id in self.tracked_ids,
                })
            self._last_bev_people = bev_snap

            # Prune vanished IDs from auxiliary state dicts (prevents 24/7 memory leaks)
            if self._frame_id % 120 == 0:
                keep_ids = set(self._tracks.keys()) | active_conf_ids
                for d_map in (
                    self.homography._speed_history,
                    self.collapse_timer._down_since,
                    self.collapse_timer._last_center,
                    self.rep_counter._stage,
                    self.rep_counter.last_angles,
                ):
                    for k in list(d_map.keys()):
                        if k not in keep_ids:
                            d_map.pop(k, None)

            annotated = self._draw_overlays(frame, display_dets, now, display_tentative)
            self.clip_recorder.push_frame(annotated, now)
            with self._frame_lock:
                self._latest_annotated = annotated

            if now - self._last_emit >= self._emit_interval:
                self._emit_detection_update(now)
                self._last_emit = now

        # Clean shutdown: close active session
        prev_session = self._session_id
        self._release_capture()
        try:
            self.hand_tracker.close()
            self.fatigue_monitor.close()
        except Exception:
            pass
        self._status = "stopped"
        self._emit(
            "camera_status",
            {"status": "stopped", "camera_id": self.camera_id, "session_id": prev_session},
        )

    def _start_new_session(self) -> None:
        self._status = "online"
        self._session_id = str(uuid.uuid4())
        self._session_start = time.time()
        self._emit(
            "camera_status",
            {
                "status": "online",
                "camera_id": self.camera_id,
                "session_id": self._session_id,
                "message": "Camera online and tracking started",
            },
        )

    def _open_capture(self) -> None:
        import platform

        for attempt in range(3):
            try:
                if self.device_index is not None:
                    if platform.system() == "Darwin":
                        self._cap = cv2.VideoCapture(self.device_index, cv2.CAP_AVFOUNDATION)
                        if not self._cap.isOpened():
                            self._cap.release()
                            self._cap = cv2.VideoCapture(self.device_index)
                    else:
                        self._cap = cv2.VideoCapture(self.device_index)
                else:
                    self._cap = cv2.VideoCapture(self.source)
                if self._cap is not None and self._cap.isOpened():
                    try:
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    if self.requested_resolution and "x" in self.requested_resolution.lower():
                        try:
                            rw, rh = self.requested_resolution.lower().split("x", 1)
                            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(rw))
                            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(rh))
                        except Exception:
                            pass
                    return
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to open capture %s (attempt %d): %s", self.camera_id, attempt + 1, exc)
                self._cap = None
            time.sleep(0.4)

    def _read_frame(self):
        if self._cap is None:
            return False, None
        return self._cap.read()

    def _process_detections(
        self, result: FrameResult, now: float, width: int, height: int
    ) -> None:
        detections = result.detections
        active_ids = set()
        with self._frame_lock:
            lines_snapshot = list(self.lines)
            zones_snapshot = list(self.zones)

        # Precompute ignore zones to exclude detections from configured analytics
        ignore_zone_ids = {z.id for z in zones_snapshot if z.enabled and z.zone_type == "ignore"}

        for det in detections:
            active_ids.add(det.track_id)
            foot = det.foot_point

            track = self._tracks.get(det.track_id)
            if track is None:
                track = {
                    "track_id": det.track_id,
                    "camera_id": self.camera_id,
                    "session_id": self._session_id,
                    "first_seen": now,
                    "last_seen": now,
                    "confidence": round(det.confidence, 4),
                    "bounding_box": [round(v, 1) for v in det.bbox],
                    "foot_point": [round(v, 1) for v in foot],
                    "visible_duration_seconds": 0.0,
                    "current_zone": None,
                    "current_zones": [],
                    "movement_direction": None,
                    "status": "active",
                }
                self._tracks[det.track_id] = track
                self._track_persist_ts[det.track_id] = now
                self.trails[det.track_id] = [(foot[0], foot[1])]
                self._emit("track_persisted", dict(track))
            else:
                prev_pts = self.trails.get(det.track_id, [])
                if prev_pts:
                    dx = foot[0] - prev_pts[-1][0]
                    dy = foot[1] - prev_pts[-1][1]
                    if math.hypot(dx, dy) > 12.0:
                        track["movement_direction"] = self._direction_label(dx, dy)
                        prev_pts.append((foot[0], foot[1]))
                        if len(prev_pts) > 24:
                            del prev_pts[:-24]
                        self.trails[det.track_id] = prev_pts
                else:
                    self.trails[det.track_id] = [(foot[0], foot[1])]
                track["last_seen"] = now
                track["confidence"] = round(det.confidence, 4)
                track["bounding_box"] = [round(v, 1) for v in det.bbox]
                track["foot_point"] = [round(v, 1) for v in foot]
                track["visible_duration_seconds"] = round(now - track["first_seen"], 2)
                track["status"] = "active"

                # Persist track snapshot periodically (~every 5s, not every frame)
                if now - self._track_persist_ts.get(det.track_id, 0.0) >= 5.0:
                    self._track_persist_ts[det.track_id] = now
                    self._emit("track_persisted", dict(track))

            # Time-weighted heatmap accumulation
            nx, ny = foot[0] / max(width, 1), foot[1] / max(height, 1)
            self.heatmap_service.add_point(nx, ny, now)

            # Check zones first so ignore zones can suppress analytics
            current_zones: List[str] = []
            in_ignore_zone = False
            for zone in zones_snapshot:
                if not zone.enabled:
                    continue
                z_events = self.zone_service.update(
                    zone_id=zone.id,
                    track_id=det.track_id,
                    foot_point=foot,
                    width=width,
                    height=height,
                    timestamp=now,
                )
                for ev in z_events:
                    if ev.event_type == "zone_enter":
                        self.dwell_service.on_enter(ev.track_id, ev.zone_id, ev.zone_name, ev.timestamp)
                        self._emit("zone_enter", {
                            "track_id": ev.track_id,
                            "session_id": self._session_id,
                            "zone_id": ev.zone_id,
                            "zone_name": ev.zone_name,
                            "zone_type": ev.zone_type,
                            "timestamp": ev.timestamp,
                            "first_seen": track["first_seen"],
                            "confidence": track["confidence"],
                            "bounding_box": track["bounding_box"],
                            "foot_point": track["foot_point"],
                        })
                    elif ev.event_type == "zone_exit":
                        self._zone_exit_times.setdefault(ev.zone_id, deque(maxlen=50)).append(ev.timestamp)
                        self.dwell_service.on_exit(
                            ev.track_id, ev.zone_id, ev.timestamp,
                            duration_seconds=ev.duration_seconds, exit_reason="zone_exit",
                        )
                        self._emit("zone_exit", {
                            "track_id": ev.track_id,
                            "session_id": self._session_id,
                            "zone_id": ev.zone_id,
                            "zone_name": ev.zone_name,
                            "zone_type": ev.zone_type,
                            "timestamp": ev.timestamp,
                            "duration_seconds": ev.duration_seconds,
                            "exit_reason": "zone_exit",
                        })
                if self.zone_service.get_dwell(zone.id, det.track_id) is not None:
                    if zone.id in ignore_zone_ids:
                        in_ignore_zone = True
                    else:
                        current_zones.append(zone.name)
            track["current_zones"] = current_zones
            track["current_zone"] = current_zones[0] if current_zones else None

            if in_ignore_zone:
                continue

            # Bidirectional virtual line crossing — properly capture and emit results!
            for line in lines_snapshot:
                if not line.enabled:
                    continue
                crossing = self.counting_service.update(
                    line_id=line.id,
                    track_id=det.track_id,
                    foot_point=foot,
                    p1_norm=line.point_a,
                    p2_norm=line.point_b,
                    width=width,
                    height=height,
                    reversed_direction=line.reversed,
                    timestamp=now,
                    dead_zone=line.dead_zone,
                    stability_frames=line.stability_frames,
                )
                if crossing.direction in {"entry", "exit"}:
                    if crossing.direction == "entry":
                        self.entries_count += 1
                        self.action_narrator.push_event(f"#{det.track_id} sneaked in through {line.name}! Welcome, suspect!", "door", crossing.timestamp, det.track_id, cooldown=2.0)
                    else:
                        self.exits_count += 1
                        self.action_narrator.push_event(f"#{det.track_id} escaped via {line.name}! Freedom!", "door", crossing.timestamp, det.track_id, cooldown=2.0)
                    self.queue_metrics.mark_served(det.track_id, crossing.timestamp)
                    tg_ev = self.tailgate_detector.check(line.id, line.name, det.track_id, crossing.direction, crossing.timestamp)
                    if tg_ev:
                        self._emit("tailgate_alert", tg_ev)
                    ww_ev = self.wrong_way_detector.check(line.id, line.name, det.track_id, crossing.direction, crossing.timestamp)
                    if ww_ev:
                        self._emit("wrong_way_alert", ww_ev)
                    ev_type = "entry_event" if crossing.direction == "entry" else "exit_event"
                    self._emit(ev_type, {
                        "line_id": line.id,
                        "line_name": line.name,
                        "track_id": det.track_id,
                        "session_id": self._session_id,
                        "direction": crossing.direction,
                        "foot_point": list(foot),
                        "timestamp": crossing.timestamp,
                        "entries": self.entries_count,
                        "exits": self.exits_count,
                        "first_seen": track["first_seen"],
                        "confidence": track["confidence"],
                        "bounding_box": track["bounding_box"],
                    })

        # Copy anonymous posture, clothing color & carried items onto track dict
        for det in detections:
            t = self._tracks.get(det.track_id)
            m = self._track_meta.get(det.track_id)
            if t is not None and m is not None:
                t["posture"] = m.get("posture", "unknown")
                t["motion_state"] = m.get("motion_state", "still")
                t["clothing_color"] = m.get("color", "unknown")
                t["carried_items"] = m.get("carried", [])
                t["fall"] = bool(m.get("fall"))
                t["hands_up"] = bool(m.get("hands_up"))

        # Evaluate crowd threshold alerts per zone
        for zone in zones_snapshot:
            if not zone.enabled or zone.max_occupancy is None:
                continue
            occ = self.zone_service.get_zone_occupancy(zone.id)
            if occ > zone.max_occupancy:
                since = self.zone_crowd_since.setdefault(zone.id, now)
                if now - since >= 5.0:
                    alert = self.alert_service.create_alert(
                        rule_id=f"zone-crowd-{zone.id}",
                        camera_id=self.camera_id,
                        zone_id=zone.id,
                        alert_type="crowd_threshold_exceeded",
                        severity="warning",
                        message=f"Zone '{zone.name}' has {occ} people (max {zone.max_occupancy})",
                    )
                    if alert:
                        if self.auto_clip_on_alert:
                            self.clip_recorder.save_clip(self.camera_id, reason="crowd_alert")
                        self._emit("alert_created", {
                            "rule_id": alert.rule_id,
                            "zone_id": zone.id,
                            "alert_type": alert.alert_type,
                            "severity": alert.severity,
                            "message": alert.message,
                            "timestamp": now,
                        })
            else:
                self.zone_crowd_since.pop(zone.id, None)

        # Mark missing tracks as temporarily_lost and expire stale ones
        for track_id, track in list(self._tracks.items()):
            if track_id not in active_ids:
                age = now - track["last_seen"]
                if age > self._track_expire_seconds:
                    track["status"] = "expired"
                    for zone in zones_snapshot:
                        ev = self.zone_service.expire_track(zone.id, track_id)
                        if ev:
                            self.dwell_service.on_expire(track_id, zone.id, now)
                            self._emit("zone_exit", {
                                "track_id": track_id,
                                "session_id": self._session_id,
                                "zone_id": ev.zone_id,
                                "zone_name": ev.zone_name,
                                "zone_type": ev.zone_type,
                                "timestamp": now,
                                "duration_seconds": ev.duration_seconds,
                                "exit_reason": "tracking_expired",
                            })
                    self._emit("track_persisted", dict(track))
                    self._tracks.pop(track_id, None)
                    self.trails.pop(track_id, None)
                    self._track_persist_ts.pop(track_id, None)
                    self._track_hits.pop(track_id, None)
                    self._posture_window.pop(track_id, None)
                    self._confirmed_ids.discard(track_id)
                elif track["status"] == "active":
                    track["status"] = "temporarily_lost"

        self.counting_service.expire_missing(active_ids, now)

    @staticmethod
    def _direction_label(dx: float, dy: float) -> str:
        if abs(dx) > abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def _draw_overlays(
        self, frame: np.ndarray, detections, now: float, tentative_dets=None
    ) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        # Apply pixelate privacy mode BEFORE drawing boxes/labels so IDs stay razor sharp!
        if self.privacy_mode == "pixelate":
            for det in detections:
                bx1, by1 = max(0, int(det.bbox[0])), max(0, int(det.bbox[1]))
                bx2, by2 = min(w, int(det.bbox[2])), min(h, int(det.bbox[3]))
                if bx2 - bx1 > 12 and by2 - by1 > 12:
                    roi = out[by1:by2, bx1:bx2]
                    sw = max(6, (bx2 - bx1) // 14)
                    sh = max(6, (by2 - by1) // 14)
                    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
                    out[by1:by2, bx1:bx2] = cv2.resize(small, (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_NEAREST)

        # Heatmap overlay (under boxes/lines so they remain legible)
        if self.show_heatmap:
            heat = self.heatmap_service.get_grid_normalized()
            if float(heat.max()) > 0:
                heat_img = cv2.resize(heat.T, (w, h), interpolation=cv2.INTER_CUBIC)
                heat_img = np.clip(heat_img, 0.0, 1.0)
                heat_img = cv2.GaussianBlur(heat_img, (0, 0), sigmaX=18, sigmaY=18)
                hmax = float(heat_img.max())
                if hmax > 0:
                    heat_img = heat_img / hmax
                heat_u8 = (heat_img * 255).astype(np.uint8)
                color_map = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
                mask = heat_u8 > 25
                alpha = (heat_u8[mask].astype(np.float32) / 255.0) * 0.55
                alpha = alpha[:, None]
                out_f = out[mask].astype(np.float32)
                cm_f = color_map[mask].astype(np.float32)
                out[mask] = (out_f * (1.0 - alpha) + cm_f * alpha).astype(np.uint8)

        # Polygon zones (hide 'ignore' mask outlines during silhouette Focus Isolation so targets stay clean)
        if self.show_zones:
            in_focus_iso = bool(self.focus_only and self.tracked_ids and self.focus_style in {"spotlight", "cutout", "blur_others"})
            overlay = out.copy()
            any_zone_drawn = False
            for zone in self.zones:
                if not zone.enabled or len(zone.polygon) < 3:
                    continue
                if in_focus_iso and zone.zone_type == "ignore":
                    continue
                any_zone_drawn = True
                pts = np.array(
                    [[int(x * w), int(y * h)] for x, y in zone.polygon], dtype=np.int32
                )
                bgr = _hex_to_bgr(zone.color)
                cv2.fillPoly(overlay, [pts], bgr)
                cv2.polylines(out, [pts], isClosed=True, color=bgr, thickness=2)
                occ = self.zone_service.get_zone_occupancy(zone.id)
                label = f"{zone.name} ({occ})"
                cv2.putText(
                    out, label, (int(pts[0][0]) + 4, max(int(pts[0][1]) - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2,
                )
            if any_zone_drawn:
                cv2.addWeighted(overlay, 0.16, out, 0.84, 0, out)

        # Virtual counting lines with directional arrows
        if self.show_lines:
            for line in self.lines:
                if not line.enabled:
                    continue
                p1 = (int(line.point_a[0] * w), int(line.point_a[1] * h))
                p2 = (int(line.point_b[0] * w), int(line.point_b[1] * h))
                color = (34, 197, 94) if not line.reversed else (68, 68, 239)
                cv2.line(out, p1, p2, color, 3)
                cv2.circle(out, p1, 5, color, -1)
                cv2.circle(out, p2, 5, color, -1)
                # Midpoint & normal arrow showing Entry direction
                mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                length = max(math.hypot(dx, dy), 1.0)
                nx, ny = -dy / length, dx / length
                if line.reversed:
                    nx, ny = -nx, -ny
                tip = (int(mx + nx * 28), int(my + ny * 28))
                cv2.arrowedLine(out, (mx, my), tip, (94, 197, 34), 2, tipLength=0.35)
                cv2.putText(
                    out, line.name, (mx + 6, max(my - 10, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                )

        # Detection & tracking overlays (each independently toggleable)
        out = self.detection_service.draw_overlay(
            out,
            detections,
            show_boxes=self.show_boxes,
            show_ids=self.show_ids,
            show_confidence=self.show_confidence,
            show_trails=self.show_trails,
            show_dwell=self.show_dwell,
            privacy_blur=self.privacy_blur,
            head_blur=self.head_blur,
            skeleton_only=self.skeleton_only,
            show_proximity=self.show_proximity,
            proximity_pairs=self._last_proximity,
            show_objects=self.show_objects,
            unattended_bags=self._last_unattended,
            show_motion=self.show_motion,
            show_status=self.show_status,
            motion_regions_norm=self.motion_guard.regions_norm,
            track_meta=self._track_meta,
            color_filter=self.color_filter,
            trails=self.trails,
            dwell_times={
                t: self._tracks[t].get("visible_duration_seconds", 0.0)
                for t in self._tracks
            },
            tentative_detections=tentative_dets or [],
            show_tentative=self.show_tentative,
            highlight_track_id=self.highlight_track_id,
            highlight_track_ids={st.get("active_id", tid) for tid, st in self._target_states.items()},
            target_speed_px_s=self._target_speed_px_s,
            target_velocity=self._target_vel,
            target_velocities={
                st.get("active_id", tid): (st["speed_px_s"], st["vel"])
                for tid, st in self._target_states.items()
            },
            focus_style=self.focus_style if (self.focus_only and self.tracked_ids) else "overlays",
            non_target_bboxes=self._last_non_target_bboxes if (self.focus_only and self.tracked_ids) else None,
        )

        # Enhanced privacy mode: silhouette (matte graphite + crisp white vector outline + subtle ID & lines)
        if self.privacy_mode == "silhouette":
            sil_canvas = np.full_like(out, (18, 19, 20))
            if self.show_lines:
                for line in self.lines:
                    if line.enabled:
                        lp1 = (int(line.point_a[0] * w), int(line.point_a[1] * h))
                        lp2 = (int(line.point_b[0] * w), int(line.point_b[1] * h))
                        cv2.line(sil_canvas, lp1, lp2, (95, 195, 95), 2, cv2.LINE_AA)
            for det in detections:
                bx1, by1, bx2, by2 = [max(0, int(v)) for v in det.bbox]
                bx2, by2 = min(w - 1, bx2), min(h - 1, by2)
                cv2.rectangle(sil_canvas, (bx1, by1), (bx2, by2), (242, 240, 236), 2, cv2.LINE_AA)
                cv2.putText(sil_canvas, f"#{det.track_id}", (bx1 + 4, max(16, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 250, 248), 1, cv2.LINE_AA)
                pinfo = self.detection_service.get_pose_attrs(det.track_id) or {}
                kps = pinfo.get("kps") or []
                for a_idx, b_idx in ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)):
                    if len(kps) > max(a_idx, b_idx) and kps[a_idx][2] > 0.35 and kps[b_idx][2] > 0.35:
                        cv2.line(sil_canvas, (int(kps[a_idx][0]), int(kps[a_idx][1])), (int(kps[b_idx][0]), int(kps[b_idx][1])), (250, 250, 248), 3, cv2.LINE_AA)
                if len(kps) > 0 and kps[0][2] > 0.35:
                    cv2.circle(sil_canvas, (int(kps[0][0]), int(kps[0][1])), max(10, int((bx2 - bx1) * 0.14)), (250, 250, 248), 2, cv2.LINE_AA)
            out = sil_canvas

        # Render surgical 21-point hand / palm / finger skeletons (banner docked in clean HTML ticker below video!)
        if self.show_hands and self._last_hands:
            draw_hands(out, self._last_hands, show_banner=self.action_narrator.show_commentary)

        # Optical flow sparse motion vectors (yellow/red on surge/panic)
        if self.show_flow and self._last_flow.get("vectors_norm"):
            fstate = self._last_flow.get("state", "calm")
            fcol = (68, 68, 239) if fstate == "panic" else ((11, 158, 245) if fstate == "surge" else (240, 200, 70))
            for vx, vy, dx, dy in self._last_flow["vectors_norm"]:
                p1 = (int(vx * w), int(vy * h))
                p2 = (int((vx + dx * 2.4) * w), int((vy + dy * 2.4) * h))
                cv2.arrowedLine(out, p1, p2, fcol, 2, tipLength=0.35)

        # Anonymous gaze / facing-direction cones (NO face ID)
        if self.show_gaze and self._last_gaze:
            for tid, gz in self._last_gaze.items():
                ox, oy = gz["origin"]
                vx, vy = gz["vector"]
                length = 64
                ex, ey = int(ox + vx * length), int(oy + vy * length)
                perp_x, perp_y = -vy * 18, vx * 18
                tri = np.array([[ox, oy], [int(ex + perp_x), int(ey + perp_y)], [int(ex - perp_x), int(ey - perp_y)]], dtype=np.int32)
                gl = out.copy()
                cv2.fillPoly(gl, [tri], (245, 195, 50))
                cv2.addWeighted(gl, 0.28, out, 0.72, 0, out)
                cv2.polylines(out, [tri], True, (245, 195, 50), 1, cv2.LINE_AA)
                cv2.putText(out, gz["direction"], (ex + 4, max(16, ey)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 245, 220), 1, cv2.LINE_AA)

        # Workspace ergonomics badge (score + status)
        if self.show_ergonomics and self._last_ergo:
            for det in detections:
                er = self._last_ergo.get(det.track_id)
                if not er:
                    continue
                bx1, by2 = int(det.bbox[0]), min(h - 10, int(det.bbox[3]) - 8)
                ec = (34, 197, 94) if er["score"] >= 78 else ((11, 158, 245) if er["score"] >= 58 else (68, 68, 239))
                lbl = f"Ergo {er['score']} | {er['status']}"
                cv2.rectangle(out, (bx1, by2 - 18), (bx1 + len(lbl) * 8 + 8, by2 + 2), (24, 20, 20), -1)
                cv2.putText(out, lbl, (bx1 + 4, by2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ec, 1, cv2.LINE_AA)

        # Repetition counter chip
        if self.show_reps and self.rep_counter.counts:
            for det in detections:
                rc = self.rep_counter.counts.get(det.track_id, 0)
                if rc > 0:
                    bx2, by1 = max(20, int(det.bbox[2]) - 74), max(22, int(det.bbox[1]) + 22)
                    cv2.rectangle(out, (bx2, by1 - 18), (bx2 + 72, by1 + 4), (24, 20, 20), -1)
                    cv2.putText(out, f"REPS: {rc}", (bx2 + 6, by1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (11, 158, 245), 1, cv2.LINE_AA)

        # Zero-shot YOLO-World custom prompt detections
        if self._last_open_vocab:
            for item in self._last_open_vocab:
                ox1, oy1, ox2, oy2 = item["bbox_px"]
                cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (235, 130, 30), 2)
                olbl = f"{item['label']} {int(item['confidence'] * 100)}%"
                cv2.rectangle(out, (ox1, max(0, oy1 - 20)), (ox1 + len(olbl) * 8 + 10, oy1), (235, 130, 30), -1)
                cv2.putText(out, olbl, (ox1 + 5, max(14, oy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Click-to-Track-Anything locked object mask & box
        if self.click_tracker.active and self.click_tracker.bbox_px is not None:
            cx1, cy1, cx2, cy2 = self.click_tracker.bbox_px
            if self.click_tracker.mask is not None and self.click_tracker.mask.shape[:2] == (h, w):
                tint = out.copy()
                tint[self.click_tracker.mask > 127] = (30, 76, 232)  # vermilion accent
                cv2.addWeighted(tint, 0.25, out, 0.75, 0, out)
            cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (30, 76, 232), 2)
            tlbl = f"LOCK: {self.click_tracker.label} ({self.click_tracker.backend})"
            cv2.rectangle(out, (cx1, max(0, cy1 - 22)), (cx1 + len(tlbl) * 8 + 10, cy1), (30, 76, 232), -1)
            cv2.putText(out, tlbl, (cx1 + 5, max(15, cy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Cross-Occlusion Ghost predicted trajectory arrows
        if self.show_ghost and self._last_ghosts:
            for g in self._last_ghosts:
                sx, sy = g.start_px
                px, py = g.predicted_px
                cv2.line(out, (sx, sy), (px, py), (11, 158, 245), 2, cv2.LINE_AA)
                cv2.circle(out, (px, py), 8, (11, 158, 245), 2, cv2.LINE_AA)
                cv2.putText(out, f"Ghost #{g.track_id} ({g.age_seconds}s)", (px + 10, max(18, py)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (11, 158, 245), 1, cv2.LINE_AA)

        # Floating live commentary ticker pill right on the video canvas!
        # (Auto-scales to fit cleanly & stays out of the way of active hand-sign subtitle banner)
        lc = (self._last_narration or {}).get("live_comment")
        if self.action_narrator.show_commentary and lc and not (self.show_hands and self._last_hands):
            c_txt = (
                lc["text"]
                .replace("—", " - ")
                .replace("–", "-")
                .replace("’", "'")
                .replace("‘", "'")
                .replace("“", '"')
                .replace("”", '"')
            )
            c_txt = c_txt.encode("ascii", "ignore").decode("ascii").strip()
            is_ai = lc.get("source") == "ai-improv"
            prefix = "AI LIVE: " if is_ai else "LIVE: "
            full_line = prefix + c_txt
            max_cw = max(160, w - 48)
            fsc, fth = 0.56, 2
            (ctw, cth), _ = cv2.getTextSize(full_line, cv2.FONT_HERSHEY_SIMPLEX, fsc, fth)
            if ctw > max_cw:
                fsc = max(0.35, fsc * (max_cw / float(ctw)))
                fth = 1 if fsc < 0.48 else 2
                (ctw, cth), _ = cv2.getTextSize(full_line, cv2.FONT_HERSHEY_SIMPLEX, fsc, fth)
            cbw, cbh = min(w - 16, ctw + 30), cth + 18
            cbx = max(8, (w - cbw) // 2)
            cby = max(8, h - cbh - 16)
            cl = out.copy()
            cv2.rectangle(cl, (cbx, cby), (cbx + cbw, cby + cbh), (20, 20, 24), -1)
            cv2.addWeighted(cl, 0.84, out, 0.16, 0, out)
            accent = (30, 76, 232) if is_ai else (11, 158, 245)  # vermilion for AI improv, amber for instant
            cv2.rectangle(out, (cbx, cby), (cbx + 4, cby + cbh), accent, -1)
            cv2.putText(out, full_line, (cbx + 14, cby + cth + 8), cv2.FONT_HERSHEY_SIMPLEX, fsc, (250, 250, 248), fth, cv2.LINE_AA)

        # Compact Obsidian Graphite LIVE / FOCUS pill inside top-left of frame (#141418 BGR)
        visible = self._last_visible_count
        if self.focus_only and self.tracked_ids:
            hud_text = f"FOCUS  |  {len(detections)}/{visible}  |  {self._metrics.capture_fps:.1f} FPS"
            dot_color = (11, 158, 245)  # Signal Amber BGR (#F59E0B)
        else:
            hud_text = f"LIVE  |  {visible}  |  {self._metrics.capture_fps:.1f} FPS"
            dot_color = (166, 184, 20)  # Signal Teal BGR (#14B8A6)
        (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        hud_layer = out.copy()
        px1, py1, px2, py2 = 12, 12, tw + 38, th + 26
        cv2.rectangle(hud_layer, (px1 + 4, py1), (px2 - 4, py2), (24, 20, 20), -1)
        cv2.rectangle(hud_layer, (px1, py1 + 4), (px2, py2 - 4), (24, 20, 20), -1)
        for cx, cy in ((px1 + 4, py1 + 4), (px2 - 4, py1 + 4), (px1 + 4, py2 - 4), (px2 - 4, py2 - 4)):
            cv2.circle(hud_layer, (cx, cy), 4, (24, 20, 20), -1, cv2.LINE_AA)
        cv2.addWeighted(hud_layer, 0.84, out, 0.16, 0, out)
        cv2.circle(out, (24, (py1 + py2) // 2), 4, dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            out, hud_text, (34, py1 + th + 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (250, 250, 248), 1, cv2.LINE_AA,
        )

        return out

    def _emit(self, event_type: str, data: dict) -> None:
        if self.on_event:
            try:
                self.on_event({
                    "type": event_type,
                    "camera_id": self.camera_id,
                    "timestamp": time.time(),
                    "data": data,
                })
            except Exception as exc:  # pragma: no cover
                logger.error("Event callback error: %s", exc)

    def get_intelligence_state(self) -> dict:
        """Thread-safe immutable snapshot for BEV radar, Hand Sign roasts & AI Lab."""
        now = time.time()
        with self._frame_lock:
            frame = self._latest_frame
            h, w = frame.shape[:2] if frame is not None else (720, 1280)

        return {
            "camera_id": self.camera_id,
            "model_name": self.model_name,
            "config": {
                "privacy_mode": self.privacy_mode,
                "show_hands": self.show_hands,
                "show_flow": self.show_flow,
                "show_ergonomics": self.show_ergonomics,
                "show_gaze": self.show_gaze,
                "show_reps": self.show_reps,
                "rep_mode": self.rep_counter.mode,
                "show_ghost": self.show_ghost,
                "sahi_boost": self.sahi_boost,
                "fatigue_enabled": self.fatigue_enabled,
                "show_commentary": self.action_narrator.show_commentary,
                "llm_improv": self.action_narrator.llm_enabled,
                "tailgate_window_s": self.tailgate_detector.window_seconds,
                "line_rules": dict(self.wrong_way_detector.rules),
            },
            "homography": self.homography.to_dict(),
            "bev_people": list(self._last_bev_people),
            "optical_flow": self._last_flow,
            "queue_metrics": self.queue_metrics.to_dict(now),
            "health": self.health_diag.last_result,
            "tailgate_events": list(self.tailgate_detector.events)[:8],
            "wrong_way_events": list(self.wrong_way_detector.events)[:8],
            "rep_total": self.rep_counter.total_reps,
            "fatigue": self.fatigue_monitor.last_metrics,
            "hand_sign": {
                "active": self.hand_tracker.active_sign,
                "history": list(self.hand_tracker.phrase_log)[:10],
                "reach_alerts": list(self.hand_interaction.reach_alerts)[:6],
                "last_trigger": self._last_gesture_trigger,
            },
            "open_vocab": self.open_vocab.status(),
            "click_track": self.click_tracker.status(w, h),
            "ghosts": [
                {"track_id": g.track_id, "age_seconds": g.age_seconds}
                for g in self._last_ghosts
            ],
            "vlm_captions": list(self.vlm_service.captions)[:10],
            "narration": self._last_narration,
        }

    def _emit_detection_update(self, now: float) -> None:
        standing = sum(1 for tid in self._confirmed_ids if self._track_meta.get(tid, {}).get("posture") == "standing")
        seated = sum(1 for tid in self._confirmed_ids if self._track_meta.get(tid, {}).get("posture") == "seated")
        targets_list = [
            {
                "track_id": tid,
                "status": self._target_states.get(tid, {}).get("status", "locked"),
                "speed_px_s": self._target_states.get(tid, {}).get("speed_px_s", 0.0),
                "moving": self._target_states.get(tid, {}).get("speed_px_s", 0.0) > 22.0,
                "locked_seconds": round(now - self._target_states[tid]["locked_at"], 1) if tid in self._target_states else 0.0,
                "posture": self._track_meta.get(tid, {}).get("posture", "unknown"),
                "color": self._track_meta.get(tid, {}).get("color", "unknown"),
                "zone": self._tracks.get(tid, {}).get("current_zone"),
            }
            for tid in self.tracked_ids
        ]
        self._emit("detection_update", {
            "visible_people": self._last_visible_count,
            "scene_total": self._last_visible_count,
            "focused_count": len([t for t in self.tracked_ids if self._target_states.get(t, {}).get("status") == "locked"]),
            "focus_only": bool(self.focus_only),
            "focus_style": self.focus_style,
            "tracked_ids": list(self.tracked_ids),
            "standing": standing,
            "seated": seated,
            "entries": self.entries_count,
            "exits": self.exits_count,
            "fps": self._metrics.capture_fps,
            "inference_latency_ms": self._metrics.inference_latency_ms,
            "resolution": self._metrics.resolution,
            "track_count": len(self._tracks),
            "pending_count": len(self._latest_tentative),
            "unattended_bags": len(self._last_unattended),
            "tampered": self.tamper_detector.status.tampered,
            "tamper_reason": self.tamper_detector.status.reason,
            "motion_percent": self.motion_guard.motion_percent,
            "motion_level": self.motion_guard.motion_level(),
            "motion_regions_count": len(self.motion_guard.regions_norm),
            "hands_count": len(self._last_hands),
            "total_fingers": sum(h.fingers_up for h in self._last_hands),
            "hands": [
                {"handedness": h.handedness, "fingers_up": h.fingers_up, "gesture": h.gesture}
                for h in self._last_hands
            ],
            "targets": targets_list,
            "target": targets_list[0] if targets_list else None,
            "zones": self.get_zone_occupancy_snapshot(),
            "timestamp": now,
        })
