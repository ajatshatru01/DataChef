#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Starting DataChef FastAPI server on http://127.0.0.1:8000 ..."
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload &
API_PID=$!

cleanup() {
  echo "Stopping servers..."
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting DataChef React frontend on http://localhost:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev
