# VisionTrack AI — TASKS.md

## Phase 1 — Foundation (DONE)
- Repository/folder structure created
- Backend: config (`device="auto"`), async SQLAlchemy 2, Alembic, logging, security (bcrypt, JWT, Fernet credential encryption, URL allowlist, login rate limiter), auth routes (first-run `GET /setup-status` & `POST /setup`, `POST /login`, `POST /users`, `GET /me`)
- Frontend: Vite + React + TypeScript + Tailwind CSS (`postcss.config.js` fixed!), Recharts, Zustand, Lucide icons, Axios API client, WebSocket singleton hook with exponential backoff & heartbeat
- Database initialized; health endpoint working; frontend↔backend proxy verified

## Phase 2 — Working AI Engine (DONE & VERIFIED ON REAL WEBCAM)
- Auto hardware selection (`cuda` → `mps` → `cpu` fallback); resolves to `mps` on Apple M4
- Pretrained YOLO model loading with local fallback (`yolo11n.pt` → `yolov8n.pt`) and warm-up
- **Per-camera isolated `DetectionService` & ByteTrack tracker state** (zero cross-camera ID leakage)
- Bounded global inference semaphore (`max_concurrent_inference`)
- `draw=False` inference so individual overlay toggles never double-draw
- Privacy blur applied to detected person bounding boxes only
- Real MJPEG streaming service decoupled from inference (`mjpeg_generator` closure fix + auth)
- Verified live on webcam device index 0 (1920×1080) with real person detection & tracking

## Phase 3 — Camera Management (DONE)
- Full Camera CRUD, connectivity test, start/stop/restart, live status (`entries`, `exits`, `fps`, `inference_fps`, `inference_latency_ms`, `resolution`, `dropped_frames`, `reconnect_count`, `stale`)
- Connection states: `connecting`, `online`, `offline`, `reconnecting`, `error`, `stopped`
- Exponential-backoff reconnection + new tracking session after >10s downtime
- Reversible Fernet credential encryption at rest; masked URLs in API responses; protocol & IP network allowlist validation
- Live overlay toggle endpoint (`GET/PATCH /cameras/{id}/overlays`)

## Phase 4 — Counting and Zones (DONE)
- Normalized dead-zone + movement segment intersection (`segments_intersect`) counting service
- Prolonged tracking gap protection (no phantom crossings) + auto re-arm
- `CameraWorker` properly captures `CountingService.update()` return values and emits `entry_event`/`exit_event`
- Safe JSON polygon serialization/parsing (`eval()` completely removed!)
- Polygon validation, ignore-zone exclusion, grace period, dwell time tracking (`dwell_service.py` zone stats bug fixed)
- Routes mounted cleanly at `/api/v1/lines/{id}` and `/api/v1/zones/{id}`

## Phase 5 — Real-Time Dashboard (DONE)
- Fixed all 34 TypeScript errors (`tsc --noEmit` passes with 0 errors)
- Fixed missing `postcss.config.js` (Tailwind CSS bundle compiles cleanly: 19.24 kB)
- MainLayout with fixed sidebar offset, dynamic page title, live socket badge, notification bell with active alert count
- Dashboard: 8 live KPI cards, Start All / Stop All, camera selector + live feed + fullscreen + stale badge + real overlay toggles, live activity timeline, active alerts, Recharts hourly entries vs exits chart
- Live Monitoring grid (1×1 / 2×2 / 3×3 / Auto) with real entries/exits/FPS & ticking stale indicator

## Phase 6 — Alerts, Analytics, Reports & Offline Video (DONE)
- Event bus (`event_bus.py`) bridging worker threads → asyncio loop → SQLite/PostgreSQL persistence + WebSockets
- Real DB-backed Analytics APIs (`summary`, `traffic`, `occupancy`, `dwell-time`, `heatmap` PNG + reset, `camera-health`)
- Physical Areas occupancy formula + manual adjustments + audit logging + negative anomaly flag
- Alerts & Alert Rules CRUD + filtering + ack/resolve
- Reports API fixed (`UnboundLocalError` resolved) with real DB queries & formula-injection-safe CSV exports
- Full offline video analysis service (`video_analysis_service.py`) with media timestamps, custom lines/zones, progress, cancel, annotated MP4 output, CSV export (isolated from live occupancy)

## Phase 7 — Testing and Verification (DONE / NOTES)
- Backend unit + integration tests: **26 passed in 4.97s**
- Frontend TypeScript check & production build: **0 errors**, built in 1.96s
- Secret & `eval()` scan: **0 issues**
- Live webcam 0 YOLO+ByteTrack benchmark (Apple M4, `mps`, `yolov8n.pt`, 1920×1080):
  - Standalone `DetectionService`: **48.0 ms avg inference (~20.8 FPS)**, 10/10 frames detected person
  - Full `CameraWorker` pipeline: **21.94 ms inference latency, 7.58 measured capture FPS** (includes overlay drawing), 228 KB annotated JPEG, 7 events emitted
- HTTP smoke tests: `/health` (200), `/api/v1/auth/setup-status` (200), `/docs` (200), Vite proxy (200)

## Remaining Unverified Items
- Interactive browser walkthrough via Chrome DevTools MCP could not connect because Chrome remote debugging (`DevToolsActivePort`) was not enabled on this host.
- Physical RTSP/IP/CCTV DVR/NVR cameras and multi-camera simultaneous streams were not connected in this environment (unit/integration tested only).
- `yolo11n.pt` weights are not bundled in the installed Ultralytics `8.2.100` release offline; the engine automatically falls back to local `yolov8n.pt`.
- Note on port `5173`: another process was already bound to `5173`, so the newly started dev server ran on `http://127.0.0.1:5174/`.
