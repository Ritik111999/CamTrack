# VisionTrack AI — Architecture

## Overview
Modular, single-node application. All inference runs locally (CPU default).

## Layers

1. **Camera Capture Worker** — opens the stream (OpenCV VideoCapture), maintains a latest-frame buffer (bounded, drops stale frames).
2. **Detection & Tracking Worker** — runs Ultralytics YOLO + ByteTrack per camera. Independent tracker state per camera; no shared tracking state between cameras.
3. **Analytics Engine** — line crossing (signed distance + stability + segment intersection), zone entry/exit (point-in-polygon + grace), dwell time, occupancy, heatmap accumulation.
4. **Annotated Frame Buffer** — draws per-camera overlays (boxes, IDs, trails, zones, lines, count, FPS).
5. **Video Stream (MJPEG)** + **WebSocket (/ws/live)** — video and metadata travel separately; one inference per camera distributed to all viewers.

## Concurrency
- One worker thread per camera; bounded queues; latest-frame processing; no inference inside HTTP handlers.
- Shared state protected by threading locks.
- `CameraManager` singleton prevents duplicate workers.

## Data flow
Camera -> capture thread -> latest frame -> track_frame(YOLO+ByteTrack) ->
counting/zone/dwell/occupancy/heatmap -> annotated frame -> MJPEG +
WebSocket broadcast -> dashboard.

## Database
SQLAlchemy 2 async, SQLite default / PostgreSQL via DATABASE_URL. Event-driven
writes; no row per frame. Entry/exit events reliably persisted with idempotency
keys; counts reconstructable after restart.

## Security
- Passwords hashed with bcrypt; JWT access tokens.
- Role-based authorization; credentials never returned in API responses.
- Bind localhost by default; configurable CORS origins.
