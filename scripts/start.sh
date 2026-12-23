#!/usr/bin/env bash
# VisionTrack AI — start script
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

echo "==> Starting VisionTrack AI"

# Start backend
cd "$BACKEND_DIR"
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi
nohup python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 > /tmp/visiontrack_backend.log 2>&1 &
echo "   Backend started (PID $!) -> http://localhost:8000"
echo "   API docs -> http://localhost:8000/docs"

# Wait for backend
for i in $(seq 1 30); do
  if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
    echo "   Backend is healthy."
    break
  fi
  sleep 1
done

# Start frontend
cd "$FRONTEND_DIR"
nohup npm run dev -- --host 127.0.0.1 --port 5173 > /tmp/visiontrack_frontend.log 2>&1 &
echo "   Frontend started (PID $!) -> http://localhost:5173"

echo "==> VisionTrack AI running."
echo "    Frontend: http://localhost:5173"
echo "    Backend:  http://localhost:8000"
echo "    Docs:     http://localhost:8000/docs"
echo "    Logs:     /tmp/visiontrack_backend.log, /tmp/visiontrack_frontend.log"
