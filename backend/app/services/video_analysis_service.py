"""Offline uploaded video analysis service.

Processes uploaded videos in chronological order using media timestamps (never wall-clock).
Completely isolated from live camera analytics and occupancy.
"""

import csv
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.core.logging import get_logger
from app.services.counting_service import CountingService
from app.services.detection_service import DetectionService
from app.services.dwell_service import DwellService
from app.services.zone_service import ZoneService

logger = get_logger(__name__)


@dataclass
class OfflineJobState:
    job_id: str
    status: str = "queued"
    progress: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    entries: int = 0
    exits: int = 0
    unique_track_sessions: int = 0
    peak_visible: int = 0
    avg_dwell_seconds: float = 0.0
    output_video_path: Optional[str] = None
    output_csv_path: Optional[str] = None
    error_message: Optional[str] = None
    events: List[dict] = field(default_factory=list)
    cancel_requested: bool = False


class VideoAnalysisService:
    """Runs offline video analysis jobs in bounded background threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, OfflineJobState] = {}
        self._threads: Dict[str, threading.Thread] = {}

    def get_state(self, job_id: str) -> Optional[OfflineJobState]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st:
                st.cancel_requested = True

    def start_job(
        self,
        job_id: str,
        file_path: str,
        lines: Optional[List[dict]] = None,
        zones: Optional[List[dict]] = None,
        conf: float = 0.35,
        model_name: Optional[str] = None,
        on_complete=None,
    ) -> OfflineJobState:
        state = OfflineJobState(job_id=job_id, status="running")
        with self._lock:
            self._jobs[job_id] = state
        t = threading.Thread(
            target=self._run_job,
            args=(state, file_path, lines or [], zones or [], conf, model_name, on_complete),
            name=f"video-job-{job_id[:8]}",
            daemon=True,
        )
        with self._lock:
            self._threads[job_id] = t
        t.start()
        return state

    def _run_job(
        self,
        state: OfflineJobState,
        file_path: str,
        lines: List[dict],
        zones: List[dict],
        conf: float,
        model_name: Optional[str],
        on_complete,
    ) -> None:
        cap = None
        writer = None
        try:
            os.makedirs(settings.exports_dir, exist_ok=True)
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                raise RuntimeError("Could not open uploaded video file")

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            state.total_frames = total_frames

            # Duration guard
            if total_frames > 0 and fps > 0:
                duration_s = total_frames / fps
                if duration_s > settings.max_video_duration_seconds:
                    raise RuntimeError(
                        f"Video duration {int(duration_s)}s exceeds limit {settings.max_video_duration_seconds}s"
                    )

            out_video = os.path.join(settings.exports_dir, f"{state.job_id}_annotated.mp4")
            out_csv = os.path.join(settings.exports_dir, f"{state.job_id}_report.csv")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_video, fourcc, fps, (w, h))

            det_svc = DetectionService(model_name=model_name or settings.model_name, conf=conf)
            det_svc.load()
            counting = CountingService()
            zone_svc = ZoneService()
            dwell_svc = DwellService()

            for idx, z in enumerate(zones):
                zid = str(z.get("id") or f"z-{idx}")
                poly = [(float(p["x"]), float(p["y"])) for p in z.get("polygon", [])]
                if len(poly) >= 3:
                    zone_svc.set_config(zid, {
                        "name": z.get("name", f"Zone {idx+1}"),
                        "zone_type": z.get("zone_type", "general"),
                        "polygon": poly,
                        "boundary_tolerance": float(z.get("boundary_tolerance", 0.01)),
                    })

            seen_tracks = set()
            trails: Dict[int, List[Tuple[float, float]]] = {}
            frame_idx = 0
            # Frame stride keeps analysis snappy on very high-FPS clips while maintaining media time
            stride = 1 if fps <= 30 else 2

            while True:
                if state.cancel_requested:
                    state.status = "cancelled"
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_idx += 1
                media_ts = (frame_idx - 1) / max(fps, 1.0)

                if stride > 1 and (frame_idx - 1) % stride != 0:
                    continue

                res = det_svc.track_frame(
                    frame,
                    camera_id=f"offline-{state.job_id}",
                    session_id=state.job_id,
                    frame_id=frame_idx,
                    timestamp=media_ts,
                    conf=conf,
                    draw=False,
                )

                visible_now = len(res.detections)
                if visible_now > state.peak_visible:
                    state.peak_visible = visible_now

                for det in res.detections:
                    seen_tracks.add(det.track_id)
                    foot = det.foot_point
                    pts = trails.setdefault(det.track_id, [])
                    pts.append(foot)
                    if len(pts) > 40:
                        del pts[:-40]

                    for lidx, line in enumerate(lines):
                        lid = str(line.get("id") or f"l-{lidx}")
                        pa = line.get("point_a", {"x": 0.0, "y": 0.5})
                        pb = line.get("point_b", {"x": 1.0, "y": 0.5})
                        cr = counting.update(
                            line_id=lid,
                            track_id=det.track_id,
                            foot_point=foot,
                            p1_norm=(float(pa["x"]), float(pa["y"])),
                            p2_norm=(float(pb["x"]), float(pb["y"])),
                            width=w,
                            height=h,
                            reversed_direction=bool(line.get("reversed", False)),
                            timestamp=media_ts,
                            dead_zone=float(line.get("dead_zone", 0.02)),
                            stability_frames=int(line.get("stability_frames", 2)),
                        )
                        if cr.direction in {"entry", "exit"}:
                            if cr.direction == "entry":
                                state.entries += 1
                            else:
                                state.exits += 1
                            state.events.append({
                                "type": cr.direction,
                                "media_time_seconds": round(media_ts, 2),
                                "frame": frame_idx,
                                "track_id": det.track_id,
                                "label": line.get("name", lid),
                            })

                    for zidx, z in enumerate(zones):
                        zid = str(z.get("id") or f"z-{zidx}")
                        zevs = zone_svc.update(zid, det.track_id, foot, w, h, timestamp=media_ts)
                        for ze in zevs:
                            if ze.event_type == "zone_enter":
                                dwell_svc.on_enter(ze.track_id, zid, ze.zone_name, media_ts)
                            else:
                                dwell_svc.on_exit(ze.track_id, zid, media_ts, duration_seconds=ze.duration_seconds)
                            state.events.append({
                                "type": ze.event_type,
                                "media_time_seconds": round(media_ts, 2),
                                "frame": frame_idx,
                                "track_id": det.track_id,
                                "label": ze.zone_name,
                                "duration_seconds": round(ze.duration_seconds, 2) if ze.duration_seconds is not None else None,
                            })

                annotated = det_svc.draw_overlay(
                    frame,
                    res.detections,
                    show_boxes=True,
                    show_ids=True,
                    show_confidence=True,
                    show_trails=True,
                    show_dwell=False,
                    trails=trails,
                )
                for line in lines:
                    pa = line.get("point_a", {"x": 0.0, "y": 0.5})
                    pb = line.get("point_b", {"x": 1.0, "y": 0.5})
                    p1 = (int(float(pa["x"]) * w), int(float(pa["y"]) * h))
                    p2 = (int(float(pb["x"]) * w), int(float(pb["y"]) * h))
                    cv2.line(annotated, p1, p2, (34, 197, 94), 3)
                for z in zones:
                    poly = [[int(float(p["x"]) * w), int(float(p["y"]) * h)] for p in z.get("polygon", [])]
                    if len(poly) >= 3:
                        cv2.polylines(annotated, [np.array(poly, dtype=np.int32)], True, (59, 130, 246), 2)

                hud = f"t={media_ts:.1f}s | Visible: {visible_now} | In: {state.entries} Out: {state.exits}"
                cv2.rectangle(annotated, (8, 8), (480, 38), (15, 23, 42), -1)
                cv2.putText(annotated, hud, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (248, 250, 252), 1, cv2.LINE_AA)
                writer.write(annotated)

                state.processed_frames = frame_idx
                state.unique_track_sessions = len(seen_tracks)
                if total_frames > 0:
                    state.progress = round(min(100.0, (frame_idx / total_frames) * 100.0), 1)

            # Write CSV report (formula-injection protected)
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                cw = csv.writer(f)
                cw.writerow(["event_type", "media_time_seconds", "frame", "track_id", "label", "duration_seconds"])
                for ev in state.events:
                    label = str(ev.get("label", ""))
                    if label and label[0] in ("=", "+", "-", "@"):
                        label = "'" + label
                    cw.writerow([
                        ev.get("type", ""),
                        ev.get("media_time_seconds", ""),
                        ev.get("frame", ""),
                        ev.get("track_id", ""),
                        label,
                        ev.get("duration_seconds", ""),
                    ])

            durs = [r.duration_seconds for r in dwell_svc.history() if r.duration_seconds is not None]
            state.avg_dwell_seconds = round(sum(durs) / len(durs), 2) if durs else 0.0
            state.output_video_path = out_video
            state.output_csv_path = out_csv
            if state.status != "cancelled":
                state.status = "completed"
                state.progress = 100.0
        except Exception as exc:
            logger.error("Video analysis job %s failed: %s", state.job_id, exc)
            state.status = "failed"
            state.error_message = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if on_complete:
                try:
                    on_complete(state)
                except Exception:
                    pass


video_analysis_service = VideoAnalysisService()
