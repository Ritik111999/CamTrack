# VisionTrack AI — Troubleshooting

## Backend won't start
- `unable to open database file`: create `backend/storage/database/` and ensure write permission.
- `greenlet required`: `pip install greenlet`.
- `No module named 'lap'`: `pip install lap` (ByteTrack dependency).
- Port 8000 already in use: stop the other process or change `BACKEND_PORT`.

## Model download
- First start downloads `yolov8n.pt` (~6 MB). If no network, place weights in
  `storage/models/` and set `MODEL_NAME` to the local file path.
- `yolo11n.pt` may not be downloadable with the installed ultralytics release;
  the service falls back to `yolov8n.pt`.

## Webcam
- On macOS, grant terminal/IDE camera permission in System Settings → Privacy → Camera.
- Test: `python3 -c "import cv2; c=cv2.VideoCapture(0); print(c.isOpened())"`.

## No detections
- Lower `CONFIDENCE_THRESHOLD` (default 0.35). Ensure `DEVICE=auto` and `IMAGE_SIZE=640`.
- Check `/cameras/{id}/status` for FPS and errors.

## Frontend
- Ensure backend running on http://localhost:8000 and `VITE_API_BASE` set.
- Stream shows stale/disconnected when the camera worker is not running.

## Logs
- Backend: `/tmp/visiontrack_backend.log` (or run uvicorn in foreground).
- Frontend: `/tmp/visiontrack_frontend.log`, browser DevTools console.
