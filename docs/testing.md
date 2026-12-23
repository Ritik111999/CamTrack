# VisionTrack AI — Testing

## Backend unit tests (deterministic, no camera)
```bash
cd backend
source .venv/bin/activate
python3 -m pytest tests/ -q
```
Tests cover: line crossing direction, duplicate crossing prevention, crossing
beyond line endpoints, standing on a line, re-arm, zone enter/exit, grace
period, dwell time, occupancy clamping, alert cooldown.

## Real-camera scenarios (verify with an actual camera; not executed here)
1. One person enters the frame.
2. One person exits the frame.
3. One person crosses the counting line (counter increments).
4. One person stands on the line (no spurious count).
5. Two people cross simultaneously.
6. Two people cross in opposite directions.
7. A person remains in a zone (dwell time).
8. A person enters a restricted area (alert).
9. Camera disconnected (offline + stale indicator + reconnect).
10. Camera reconnected (resume, new tracking session).
11. Application restart (counts persist).
12. Video with no people (zero detections).
13. Camera unavailable/access denied (error status).
14. Model download failure (falls back to yolov8n.pt).
15. High CPU usage (graceful degradation, frame dropping).

Report any scenario that could not be executed due to missing hardware.
