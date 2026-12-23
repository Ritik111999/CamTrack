# VisionTrack AI

Real-time, locally-run AI-powered people detection, tracking, counting, and video
analytics platform. All video processing runs on CPU by default. No paid AI APIs,
no facial recognition, no biometrics, no cloud account required.

## Features

- People detection with a pretrained YOLO model (default `yolov8n.pt`; configurable to `yolo11n.pt`/`yolo11s.pt`/`yolo11m.pt`)
- ByteTrack anonymous person tracking (tracking IDs scoped per camera session)
- Webcam, USB camera, IP/RTSP, HTTP/MJPEG, DVR/NVR, and local/recorded MP4 input
- Virtual counting lines with bidirectional entry/exit counting
- Polygon zones with dwell time and occupancy
- Crowd/excessive-dwell/restricted-zone alerts with cooldown and ack/resolve
- Movement heatmaps (live/hourly/daily) with PNG export
- Real-time dashboard via WebSockets + MJPEG video stream
- Camera CRUD, health monitoring, reconnection with exponential backoff
- Video upload & offline analysis (counts never affect live occupancy)
- Role-based auth (administrator/operator/viewer), audit logs, CSV export
- SQLite (default) or PostgreSQL via `DATABASE_URL`

## Tech stack

Backend: Python 3.9+, FastAPI, Uvicorn, OpenCV, Ultralytics YOLO, ByteTrack,
NumPy, Shapely, SQLAlchemy 2, Alembic, WebSockets, Pytest.

Frontend: React, TypeScript, Vite, Tailwind CSS, Lucide React, Recharts,
React Router, TanStack Query (axios), Zustand.

Database: SQLite (dev) / PostgreSQL (DATABASE_URL).

## Licenses (relevant to commercial deployment)

- YOLO/ultralytics: AGPL-3.0 (ultralytics package) — review for commercial use.
  Pretrained model weights (`yolov8n.pt` etc.) are released by Ultralytics.
- OpenCV: Apache 2.0 (opencv-python-headless).
- PyTorch: BSD-style.
- FastAPI, SQLAlchemy, etc.: MIT / BSD / Apache-compatible.
- ByteTrack (in ultralytics): included with the package.
Review each dependency's license before commercial deployment.

## Prerequisites

- Python 3.9+ (3.11+ recommended)
- Node.js 18+ and npm
- ffmpeg (optional, for video upload decoding)
- Webcam access (for laptop webcam)

## Installation (native — recommended for laptop webcam)

```bash
# 1. Clone / create the project
cd visiontrack-ai

# 2. Run setup (creates venv, installs Python + Node deps)
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh

# 3. Review backend/.env (model, camera settings, storage paths)

# 4. Start the application
./scripts/start.sh
```

Expected URLs:
- Frontend: http://localhost:5173
- Backend:  http://localhost:8000
- API docs: http://localhost:8000/docs

### Manual backend start

```bash
cd backend
cp .env.example .env   # if not already
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The first start downloads the pretrained model (~6 MB) and creates the SQLite
database plus a first administrator account.

### Manual frontend start

```bash
cd frontend
npm install
npm run dev   # http://localhost:5173
```

## First administrator

On first run, create an administrator. The backend seeds an admin from
`FIRST_ADMIN_EMAIL` / `FIRST_ADMIN_PASSWORD` in `backend/.env`. If you did not set
a password, create one via the database or add `FIRST_ADMIN_PASSWORD` to `.env`
and restart.

Default seed used in docs: email `admin@visiontrack.local`. Set a strong password
in `.env`; there is no publicly known default password.

## Docker

```bash
docker compose up --build
```

Backend on http://localhost:8000, frontend on http://localhost:5173.
Container webcam passthrough is limited; native install is recommended for
laptop webcams. RTSP/IP cameras work in containers when reachable from the
container network.

## Configuration

See `backend/.env.example`. Key variables:

- `MODEL_NAME` (default yolov8n.pt), `IMAGE_SIZE` (640), `TARGET_FPS` (15)
- `CONFIDENCE_THRESHOLD` (0.35), `IOU_THRESHOLD` (0.5), `DEVICE` (auto)
- `DATABASE_URL` (sqlite default; PostgreSQL supported)
- `DEFAULT_TIMEZONE` (Asia/Kolkata), `RETENTION_DAYS` (30)

## Using the application

1. Open http://localhost:5173 and sign in as administrator.
2. Go to Cameras → Add Camera. Choose "Webcam" and device index `0` for the
   laptop webcam, or enter an RTSP/HTTP stream URL for IP cameras.
3. Test connectivity, then Start the camera.
4. Open Dashboard or Live Monitoring to view the live annotated feed with
   tracking IDs, counts, and FPS.
5. In Zones & Lines, draw virtual counting lines and polygon zones on the feed.
6. Crossing a counting line increments entries/exits; zone dwell time is tracked.
7. Configure alerts under Settings / Alerts. View Analytics and export CSV reports.
8. Upload a recorded video under Video Upload for offline analysis when no camera
   is available.

## Testing

Backend unit tests (deterministic, no camera required):

```bash
cd backend
source .venv/bin/activate
python3 -m pytest tests/ -q
```

## Project structure

```
visiontrack-ai/
  backend/       FastAPI application (app/, migrations/, tests/)
  frontend/      React + Vite + TypeScript frontend
  storage/       models, uploads, exports, database
  scripts/       setup.sh, start.sh
  docs/          architecture, camera-setup, api, testing, troubleshooting
  docker-compose.yml
```

## Known limitations & verified hardware

### Verified on this machine (Apple M4, 16 GB RAM, macOS)
- Real laptop webcam (device index `0`, 1920×1080) tested end-to-end with `yolov8n.pt` + ByteTrack on Apple Silicon **MPS** (`DEVICE=auto`):
  - Standalone `DetectionService`: ~48.0 ms avg inference (~20.8 FPS) across 10 live frames (10/10 frames detected person).
  - Full `CameraWorker` pipeline (capture + inference + overlays + JPEG encoding + event bus): 21.94 ms inference latency, 7.58 measured capture FPS, 228 KB annotated JPEG frame.
- Backend test suite: `26 passed` (geometry, counting edge cases, zones/dwell, alerts, encryption, URL validation, RBAC, full API integration).
- Frontend TypeScript check & Vite build: `0 errors`, Tailwind CSS compiled cleanly.

### Pending / unverified
- Physical RTSP/IP/CCTV DVR/NVR cameras and multi-camera simultaneous live hardware testing.
- `yolo11n.pt` is not downloadable via the installed Ultralytics `8.2.100` release; the service falls back to local `yolov8n.pt` automatically. Place `yolo11n.pt` in `backend/storage/models/` to use it directly.
- Automated Chrome browser visual walkthrough (requires Chrome remote debugging enabled).
- No facial recognition, biometrics, audio capture, or external video transmission by default.
