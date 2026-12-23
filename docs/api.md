# VisionTrack AI — API Reference

Base path: `/api/v1` is used conceptually; routes are mounted at root in this version.

## Auth
- `POST /auth/login` — email/password -> `{access_token, token_type}`
- `POST /auth/logout`
- `GET /auth/me` — current user

## Cameras
- `GET /cameras` — list
- `POST /cameras` — create (admin)
- `GET /cameras/{id}`
- `PATCH /cameras/{id}` (admin)
- `DELETE /cameras/{id}` (admin)
- `POST /cameras/{id}/test` — connectivity test
- `POST /cameras/{id}/start` — start detection
- `POST /cameras/{id}/stop`
- `POST /cameras/{id}/restart`
- `GET /cameras/{id}/status` — live status + FPS + visible count
- `GET /cameras/{id}/stream` — MJPEG stream

## Tracking
- `GET /tracks`, `GET /tracks/active`, `GET /tracks/{id}`, `GET /tracks/{id}/events`

## Counting lines
- `GET /cameras/{id}/lines`, `POST /cameras/{id}/lines`, `PATCH /lines/{id}`, `DELETE /lines/{id}`

## Zones
- `GET /cameras/{id}/zones`, `POST /cameras/{id}/zones`, `PATCH /zones/{id}`, `DELETE /zones/{id}`

## Analytics
- `GET /analytics/summary`, `/traffic`, `/occupancy`, `/dwell-time`, `/heatmap`, `/camera-health`

## Areas / occupancy
- `GET /areas`, `POST /areas`, `GET /areas/{id}/occupancy`, `POST /areas/{id}/adjustments`

## Alerts
- `GET /alerts`, `GET /alerts/{id}`, `POST /alerts/{id}/acknowledge`, `POST /alerts/{id}/resolve`

## Reports
- `GET /reports/summary`, `/crossings`, `/zones`, `/alerts`, `/export` (CSV)

## Video analysis
- `POST /videos/upload`, `GET /videos/jobs`, `GET /videos/jobs/{id}`,
  `POST /videos/jobs/{id}/cancel`, `DELETE /videos/jobs/{id}`

## System
- `GET /health`, `GET /system/status`, `GET /settings`, `PATCH /settings`

## WebSocket
- `GET /ws/live?token=...` — real-time events (camera_status, detection_update,
  tracking_update, occupancy_update, entry_event, exit_event, zone_enter,
  zone_exit, alert_created, alert_resolved, system_health)

Interactive docs: `http://localhost:8000/docs` (Swagger/OpenAPI).
