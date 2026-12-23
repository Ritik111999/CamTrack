# VisionTrack AI — Camera Setup

## Supported sources
- Laptop webcam: device index `0` (type `webcam`)
- External USB webcam: device index `1, 2, ...` (type `usb`)
- IP camera: RTSP URL `rtsp://user:pass@ip:port/stream` (type `rtsp` or `ip`)
- HTTP/MJPEG stream URL (type `http_mjpeg`)
- CCTV DVR/NVR exposing RTSP/HTTP stream
- Local MP4 / recorded video (type `file`) — via Video Upload

## Adding a camera
1. Sign in as administrator.
2. Cameras → Add Camera.
3. Fill name, type, device index or stream URL, username/password if required,
   resolution, target FPS, confidence, model, timezone.
4. Test connectivity → then Start.

## Credentials
Camera passwords are hashed/obscured and never returned in API responses or logs.
Restrict RTSP targets to administrator-approved networks (`RTSP_ALLOWED_NETWORKS`).

## Reconnection
On disconnect: camera marked offline, event recorded, dashboard notified,
reconnection attempted with exponential backoff; a new tracking session starts
after a significant gap. Last known count is shown with a stale-data indicator;
a disconnected camera is never interpreted as zero occupancy.
