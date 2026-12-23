"""CameraManager: manages independent per-camera workers and lifecycle."""

import threading
import time
from typing import Dict, List, Optional

from app.core.logging import get_logger
from app.services.camera_worker import CameraWorker, LineConfig, ZoneConfig
from app.services.detection_service import DetectionService

logger = get_logger(__name__)


class CameraManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._workers: Dict[str, CameraWorker] = {}
        self._started = False
        self._default_model_status = "unloaded"

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        logger.info("CameraManager started (per-camera isolated trackers)")

    def shutdown(self) -> None:
        with self._lock:
            workers = list(self._workers.items())
            self._workers.clear()
        for _, worker in workers:
            worker.stop()
        logger.info("CameraManager shutdown complete")

    # ---------- worker access ----------

    def get_worker(self, camera_id: str) -> Optional[CameraWorker]:
        with self._lock:
            return self._workers.get(camera_id)

    def list_workers(self) -> Dict[str, CameraWorker]:
        with self._lock:
            return dict(self._workers)

    # ---------- lifecycle ----------

    def start_camera(
        self,
        camera_id: str,
        source: str,
        device_index: Optional[int],
        target_fps: int,
        conf: float,
        model_name: Optional[str],
        on_event,
        lines: Optional[List[LineConfig]] = None,
        zones: Optional[List[ZoneConfig]] = None,
        resolution: Optional[str] = None,
        initial_entries: int = 0,
        initial_exits: int = 0,
    ) -> bool:
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None and existing._thread is not None and existing._thread.is_alive():
                existing.resume()
                if lines is not None:
                    existing.set_lines(lines)
                if zones is not None:
                    existing.set_zones(zones)
                return True

            # Each camera gets its OWN isolated DetectionService + ByteTrack state!
            det_service = DetectionService(model_name=model_name, conf=conf)
            worker = CameraWorker(
                camera_id=camera_id,
                source=source,
                device_index=device_index,
                detection_service=det_service,
                target_fps=target_fps,
                conf=conf,
                model_name=model_name,
                on_event=on_event,
                resolution=resolution,
                initial_entries=initial_entries,
                initial_exits=initial_exits,
            )
            if lines:
                worker.set_lines(lines)
            if zones:
                worker.set_zones(zones)
            ok = worker.start()
            if ok:
                self._workers[camera_id] = worker
            return ok

    def stop_camera(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker:
            worker.stop()

    def pause_camera(self, camera_id: str) -> None:
        worker = self.get_worker(camera_id)
        if worker:
            worker.pause()

    def resume_camera(self, camera_id: str) -> None:
        worker = self.get_worker(camera_id)
        if worker:
            worker.resume()

    def restart_camera(
        self,
        camera_id: str,
        source: str,
        device_index: Optional[int],
        target_fps: int,
        conf: float,
        model_name: Optional[str],
        on_event,
        lines: Optional[List[LineConfig]] = None,
        zones: Optional[List[ZoneConfig]] = None,
        resolution: Optional[str] = None,
        initial_entries: int = 0,
        initial_exits: int = 0,
    ) -> bool:
        self.stop_camera(camera_id)
        time.sleep(0.3)
        return self.start_camera(
            camera_id=camera_id,
            source=source,
            device_index=device_index,
            target_fps=target_fps,
            conf=conf,
            model_name=model_name,
            on_event=on_event,
            lines=lines,
            zones=zones,
            resolution=resolution,
            initial_entries=initial_entries,
            initial_exits=initial_exits,
        )

    def is_running(self, camera_id: str) -> bool:
        worker = self.get_worker(camera_id)
        return worker is not None and worker.is_running()

    def status(self, camera_id: str) -> Optional[str]:
        worker = self.get_worker(camera_id)
        return worker.status() if worker else None

    def get_frame(self, camera_id: str):
        worker = self.get_worker(camera_id)
        return worker.get_latest_frame() if worker else None

    def get_metrics(self, camera_id: str):
        worker = self.get_worker(camera_id)
        return worker.get_metrics() if worker else None

    def get_tracks(self, camera_id: str) -> list:
        worker = self.get_worker(camera_id)
        return worker.get_tracks() if worker else []

    def get_track(self, camera_id: str, track_id: int):
        worker = self.get_worker(camera_id)
        return worker.get_track(track_id) if worker else None

    def snapshot_all(self) -> List[dict]:
        """Fresh snapshot of all running camera workers for WebSocket reconnect."""
        out = []
        for cid, w in self.list_workers().items():
            metrics = w.get_metrics()
            tracks = w.get_tracks()
            visible = sum(1 for t in tracks if t.get("status") == "active")
            out.append({
                "camera_id": cid,
                "status": w.status(),
                "visible_people": visible,
                "entries": w.entries_count,
                "exits": w.exits_count,
                "fps": metrics.capture_fps,
                "inference_latency_ms": metrics.inference_latency_ms,
                "resolution": metrics.resolution,
                "stale": w.is_stale(),
            })
        return out

    # ---------- overlays ----------

    def set_overlays(self, camera_id: str, **flags) -> None:
        worker = self.get_worker(camera_id)
        if worker:
            worker.set_overlays(**flags)

    def set_lines(self, camera_id: str, lines) -> None:
        worker = self.get_worker(camera_id)
        if worker:
            worker.set_lines(lines)

    def set_zones(self, camera_id: str, zones) -> None:
        worker = self.get_worker(camera_id)
        if worker:
            worker.set_zones(zones)
