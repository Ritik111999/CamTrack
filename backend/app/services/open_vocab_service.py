"""Zero-shot open-vocabulary detection, click-to-track segmentation, SAHI tiling & export.

All heavy models are lazy-loaded strictly on demand so live person-tracking FPS stays unaffected.
Uses ONLY pretrained Ultralytics weights (zero custom training).
"""

import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


# ---------- 1. Live Text-Prompt Detection (YOLO-World) ----------

class OpenVocabDetector:
    """Detect arbitrary user-typed objects via YOLO-World (yolov8s-worldv2.pt)."""

    def __init__(self, check_interval: float = 0.85, conf: float = 0.28):
        self.check_interval = check_interval
        self.conf = conf
        self.prompts: List[str] = []
        self._model = None
        self._attempted = False
        self._lock = threading.Lock()
        self.load_error: Optional[str] = None
        self._last_ts: float = -10.0
        self.last_results: List[dict] = []

    def set_prompts(self, raw_prompts: List[str]) -> dict:
        cleaned = [p.strip()[:48] for p in raw_prompts if p.strip()]
        cleaned = list(dict.fromkeys(cleaned))[:12]
        with self._lock:
            self.prompts = cleaned
            self.last_results = []
            self._last_ts = -10.0
            if not cleaned:
                return {"enabled": False, "prompts": [], "status": "cleared"}
            if self._model is not None:
                try:
                    self._model.set_classes(cleaned)
                except Exception as exc:
                    self.load_error = str(exc)
                    return {"enabled": False, "prompts": cleaned, "status": "error", "error": self.load_error}
        return {"enabled": True, "prompts": cleaned, "status": "ready" if self._model else "loading_on_next_frame"}

    def _ensure_loaded(self):
        if self._model is not None or self._attempted:
            return self._model
        self._attempted = True
        try:
            from ultralytics import YOLOWorld
            cand = os.path.join(settings.models_dir, "yolov8s-worldv2.pt")
            target = cand if os.path.exists(cand) else "yolov8s-worldv2.pt"
            model = YOLOWorld(target)
            if self.prompts:
                model.set_classes(self.prompts)
            self._model = model
            self.load_error = None
            logger.info("YOLO-World loaded from %s", target)
        except Exception as exc:
            self.load_error = f"YOLO-World unavailable: {exc}"
            logger.warning(self.load_error)
            self._model = None
        return self._model

    def detect(self, frame_bgr: np.ndarray, now: float, device: str = "cpu") -> List[dict]:
        if not self.prompts:
            return []
        if (now - self._last_ts) < self.check_interval:
            return self.last_results
        self._last_ts = now
        model = self._ensure_loaded()
        if model is None:
            return []
        h, w = frame_bgr.shape[:2]
        out: List[dict] = []
        try:
            with self._lock:
                model.set_classes(self.prompts)
                res = model.predict(frame_bgr, conf=self.conf, imgsz=640, device=device, verbose=False)
            if res and res[0].boxes is not None:
                boxes = res[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy()
                names = res[0].names or {}
                for b, c, cid in zip(xyxy, confs, clss):
                    lbl = names.get(int(cid), self.prompts[int(cid)] if int(cid) < len(self.prompts) else "object")
                    out.append({
                        "label": str(lbl),
                        "confidence": round(float(c), 2),
                        "bbox_px": [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                        "bbox_norm": [
                            round(float(b[0]) / max(w, 1), 4),
                            round(float(b[1]) / max(h, 1), 4),
                            round(float(b[2]) / max(w, 1), 4),
                            round(float(b[3]) / max(h, 1), 4),
                        ],
                    })
        except Exception as exc:
            self.load_error = str(exc)
            logger.debug("YOLO-World detect error: %s", exc)
        self.last_results = out[:24]
        return self.last_results

    def status(self) -> dict:
        return {
            "enabled": bool(self.prompts),
            "prompts": list(self.prompts),
            "model_loaded": self._model is not None,
            "error": self.load_error,
            "detections": list(self.last_results),
        }


# ---------- 2. Click-to-Track-Anything (FastSAM-s + OpenCV fallback) ----------

class ClickSegmentTracker:
    """Click any object/person point to lock an exact mask & follow it across frames."""

    def __init__(self):
        self._lock = threading.Lock()
        self._fastsam = None
        self._attempted = False
        self.active: bool = False
        self.label: str = "Locked Object"
        self.bbox_px: Optional[Tuple[int, int, int, int]] = None
        self.mask: Optional[np.ndarray] = None  # uint8 HxW
        self._template_hist: Optional[np.ndarray] = None
        self._last_ts: float = 0.0
        self.backend: str = "none"

    def _ensure_fastsam(self):
        if self._fastsam is not None or self._attempted:
            return self._fastsam
        self._attempted = True
        try:
            from ultralytics import FastSAM
            cand = os.path.join(settings.models_dir, "FastSAM-s.pt")
            target = cand if os.path.exists(cand) else "FastSAM-s.pt"
            self._fastsam = FastSAM(target)
            logger.info("FastSAM loaded from %s", target)
        except Exception as exc:
            logger.info("FastSAM unavailable (using GrabCut mask fallback): %s", exc)
            self._fastsam = None
        return self._fastsam

    def lock_at_point(self, frame_bgr: np.ndarray, nx: float, ny: float, label: str = "Object") -> dict:
        h, w = frame_bgr.shape[:2]
        px = int(max(4, min(w - 5, nx * w)))
        py = int(max(4, min(h - 5, ny * h)))
        mask_out: Optional[np.ndarray] = None
        backend = "grabcut"

        sam = self._ensure_fastsam()
        if sam is not None:
            try:
                res = sam(frame_bgr, device="cpu", retina_masks=True, imgsz=512, conf=0.35, iou=0.7, verbose=False)
                if res and res[0].masks is not None:
                    data = res[0].masks.data.cpu().numpy()
                    # Choose smallest mask containing clicked point
                    best_area = 1e12
                    for m in data:
                        if m.shape[:2] != (h, w):
                            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                        if m[py, px] > 0.5:
                            area = float((m > 0.5).sum())
                            if 120 < area < best_area:
                                best_area = area
                                mask_out = (m > 0.5).astype(np.uint8) * 255
                                backend = "fastsam"
            except Exception as exc:
                logger.debug("FastSAM point segment failed, falling back to GrabCut: %s", exc)

        if mask_out is None:
            # Instant zero-download local GrabCut fallback centered on clicked object
            half_w, half_h = max(36, w // 9), max(36, h // 7)
            rx1 = max(2, px - half_w)
            ry1 = max(2, py - half_h)
            rx2 = min(w - 2, px + half_w)
            ry2 = min(h - 2, py + half_h)
            gc_mask = np.zeros((h, w), np.uint8)
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(frame_bgr, gc_mask, (rx1, ry1, rx2 - rx1, ry2 - ry1), bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
                mask_out = np.where((gc_mask == 2) | (gc_mask == 0), 0, 255).astype(np.uint8)
            except Exception:
                mask_out = np.zeros((h, w), np.uint8)
                cv2.rectangle(mask_out, (rx1, ry1), (rx2, ry2), 255, -1)

        ys, xs = np.where(mask_out > 127)
        if len(xs) < 40:
            return {"active": False, "error": "Could not lock object mask at that point."}
        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        # Store anonymous HSV appearance histogram for lightweight frame-to-frame tracking
        roi = frame_bgr[by1:by2 + 1, bx1:bx2 + 1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask_out[by1:by2 + 1, bx1:bx2 + 1], [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        with self._lock:
            self.mask = mask_out
            self.bbox_px = (bx1, by1, bx2, by2)
            self.label = label.strip()[:32] or "Locked Object"
            self.active = True
            self.backend = backend
            self._last_ts = time.time()
            self._template_hist = hist
        return self.status(w, h)

    def update(self, frame_bgr: np.ndarray, now: float) -> Optional[Tuple[int, int, int, int]]:
        """Track locked object smoothly via CamShift back-projection (thread-safe)."""
        with self._lock:
            if not self.active or self.bbox_px is None or self._template_hist is None:
                return None
            if (now - self._last_ts) < 0.08:
                return self.bbox_px
            self._last_ts = now
            x1, y1, x2, y2 = self.bbox_px
            hist_copy = self._template_hist
            cur_mask = self.mask
        h, w = frame_bgr.shape[:2]
        bw, bh = max(12, x2 - x1), max(12, y2 - y1)
        try:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject([hsv], [0, 1], hist_copy, [0, 180, 0, 256], 1)
            term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 6, 2)
            _, win = cv2.meanShift(bp, (x1, y1, bw, bh), term)
            nx1, ny1, nw, nh = win
            nx1 = int(0.65 * nx1 + 0.35 * x1)
            ny1 = int(0.65 * ny1 + 0.35 * y1)
            nx1 = max(0, min(w - bw, nx1))
            ny1 = max(0, min(h - bh, ny1))
            dx, dy = nx1 - x1, ny1 - y1
            new_mask = cur_mask
            if cur_mask is not None and (dx != 0 or dy != 0):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                new_mask = cv2.warpAffine(cur_mask, M, (w, h))
            with self._lock:
                if self.active:
                    self.bbox_px = (nx1, ny1, nx1 + bw, ny1 + bh)
                    self.mask = new_mask
        except Exception:
            pass
        return self.bbox_px

    def clear(self) -> None:
        with self._lock:
            self.active = False
            self.bbox_px = None
            self.mask = None
            self._template_hist = None
            self.backend = "none"

    def status(self, w: int = 1, h: int = 1) -> dict:
        bn = None
        if self.bbox_px is not None:
            bx1, by1, bx2, by2 = self.bbox_px
            bn = [round(bx1 / max(w, 1), 4), round(by1 / max(h, 1), 4), round(bx2 / max(w, 1), 4), round(by2 / max(h, 1), 4)]
        return {"active": self.active, "label": self.label, "backend": self.backend, "bbox_norm": bn}


# ---------- 3. SAHI-Style Tiled Inference (Far Corner / Wide-Area Boost) ----------

def run_sahi_tiled_person_detect(
    model,
    frame_bgr: np.ndarray,
    conf: float = 0.32,
    iou_nms: float = 0.45,
    device: str = "cpu",
    tile_size: int = 640,
    overlap: float = 0.22,
) -> List[Tuple[Tuple[float, float, float, float], float]]:
    """Pure OpenCV + Ultralytics overlapping tile detector for tiny/distant corner people."""
    if model is None:
        return []
    h, w = frame_bgr.shape[:2]
    tw = min(w, tile_size)
    th = min(h, tile_size)
    step_x = max(120, int(tw * (1.0 - overlap)))
    step_y = max(120, int(th * (1.0 - overlap)))

    xs = list(range(0, max(1, w - tw + 1), step_x))
    if not xs or xs[-1] + tw < w:
        xs.append(max(0, w - tw))
    ys = list(range(0, max(1, h - th + 1), step_y))
    if not ys or ys[-1] + th < h:
        ys.append(max(0, h - th))

    boxes_all: List[List[float]] = []
    confs_all: List[float] = []
    # Cap grid to max 4 tiles on standard 720p/1080p webcams so latency stays practical
    coords = [(x, y) for y in ys for x in xs][:6]
    for tx, ty in coords:
        crop = frame_bgr[ty:ty + th, tx:tx + tw]
        if crop.size == 0:
            continue
        res = model.predict(crop, classes=[0], conf=conf, imgsz=640, device=device, verbose=False)
        if not res or res[0].boxes is None:
            continue
        xyxy = res[0].boxes.xyxy.cpu().numpy()
        cf = res[0].boxes.conf.cpu().numpy()
        for b, c in zip(xyxy, cf):
            gx1, gy1, gx2, gy2 = float(b[0] + tx), float(b[1] + ty), float(b[2] + tx), float(b[3] + ty)
            boxes_all.append([gx1, gy1, gx2 - gx1, gy2 - gy1])
            confs_all.append(float(c))

    if not boxes_all:
        return []
    idxs = cv2.dnn.NMSBoxes(boxes_all, confs_all, score_threshold=conf, nms_threshold=iou_nms)
    out: List[Tuple[Tuple[float, float, float, float], float]] = []
    if len(idxs) > 0:
        for i in np.array(idxs).flatten():
            x, y, bw, bh = boxes_all[int(i)]
            out.append(((x, y, x + bw, y + bh), confs_all[int(i)]))
    return out


# ---------- 4. One-Click Model Acceleration Exporter (ONNX / CoreML) ----------

def export_optimized_model(model_name: str, fmt: str = "onnx") -> dict:
    """Export pretrained YOLO weights to ONNX or CoreML (Apple Neural Engine)."""
    fmt = fmt.lower().strip()
    if fmt not in {"onnx", "coreml"}:
        return {"ok": False, "error": f"Unsupported export format '{fmt}'. Choose onnx or coreml."}
    if fmt == "onnx":
        try:
            import onnx  # noqa: F401
        except ImportError:
            return {
                "ok": False,
                "format": fmt,
                "error": "Package 'onnx' is not installed yet.",
                "install_cmd": "pip install onnx onnxruntime",
            }
    if fmt == "coreml":
        try:
            import coremltools  # noqa: F401
        except ImportError:
            return {
                "ok": False,
                "format": fmt,
                "error": "Package 'coremltools' is not installed yet.",
                "install_cmd": "pip install coremltools",
            }
    try:
        from ultralytics import YOLO
        cand = os.path.join(settings.models_dir, model_name)
        src = cand if os.path.exists(cand) else model_name
        model = YOLO(src)
        exported_path = model.export(format=fmt, imgsz=640, half=(fmt == "coreml"))
        return {"ok": True, "format": fmt, "model": model_name, "exported_path": str(exported_path)}
    except Exception as exc:
        return {"ok": False, "format": fmt, "model": model_name, "error": str(exc)}
