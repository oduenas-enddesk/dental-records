#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "→ Creating virtualenv at $VENV_DIR (Python: $($PYTHON_BIN --version))"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "→ Upgrading pip"
python -m pip install --upgrade pip --quiet

echo "→ Installing requirements"
pip install -r requirements.txt

PORT="${PORT:-7860}"
echo
echo "✅ Ready. Open: http://localhost:${PORT}"
echo "   First /segment call will download best_model.pth (~614 MB) into ./models/"
echo
exec python -m uvicorn app:app --host 0.0.0.0 --port "$PORT"
