#!/usr/bin/env bash
# VisionTrack AI — setup script (macOS / Linux)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

echo "==> VisionTrack AI setup"
echo "==> Creating storage directories"
mkdir -p "$ROOT_DIR/storage/database" "$ROOT_DIR/storage/uploads" "$ROOT_DIR/storage/exports" "$ROOT_DIR/storage/models"

echo "==> Backend Python virtual environment"
if [ ! -d "$BACKEND_DIR/.venv" ]; then
  python3 -m venv "$BACKEND_DIR/.venv"
fi
source "$BACKEND_DIR/.venv/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install -r "$BACKEND_DIR/requirements.txt"

echo "==> Environment file"
if [ ! -f "$BACKEND_DIR/.env" ]; then
  cp "$BACKEND_DIR/.env.example" "$BACKEND_DIR/.env"
  echo "   Created backend/.env from .env.example (edit it if needed)"
fi

echo "==> Frontend dependencies"
cd "$FRONTEND_DIR"
npm install

echo "==> Setup complete."
echo "    Backend:  $BACKEND_DIR"
echo "    Frontend: $FRONTEND_DIR"
echo "    Run: ./scripts/start.sh"
