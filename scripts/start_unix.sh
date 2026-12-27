#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT=8501
NO_BROWSER=0
FORCE_INSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="$2"; shift 2 ;;
    --no-browser)
      NO_BROWSER=1; shift ;;
    --force-install)
      FORCE_INSTALL=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--port 8501] [--no-browser] [--force-install]"
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

VENV_DIR="$ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
HASH_FILE="$VENV_DIR/.requirements.sha256"

find_python() {
  for candidate in python3.12 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  echo "Python >= 3.11 not found. Please install Python 3.11+ first." >&2
  exit 1
}

echo "============================================================"
echo "  Greenhouse Energy Lens - Open Clean-room Demo"
echo "  Notice: Built-in data is 100% synthetic, not field measured."
echo "============================================================"

if [[ ! -x "$VENV_PY" ]]; then
  PY_BIN="$(find_python)"
  echo "[1/3] Creating virtual environment .venv with $PY_BIN ..."
  "$PY_BIN" -m venv "$VENV_DIR"
else
  echo "[1/3] Reusing existing virtual environment .venv"
fi

REQ_HASH="$("$VENV_PY" -c "import hashlib; print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())")"
SAVED_HASH=""
[[ -f "$HASH_FILE" ]] && SAVED_HASH="$(tr -d ' \r\n' < "$HASH_FILE")"

if [[ "$FORCE_INSTALL" -eq 1 || "$REQ_HASH" != "$SAVED_HASH" ]]; then
  echo "[2/3] Installing dependencies from requirements.txt ..."
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install -r requirements.txt
  printf '%s\n' "$REQ_HASH" > "$HASH_FILE"
else
  echo "[2/3] Dependency hash unchanged; skipping reinstall."
fi

HEADLESS="false"
[[ "$NO_BROWSER" -eq 1 ]] && HEADLESS="true"

echo "[3/3] Starting Streamlit at http://localhost:${PORT}"
exec "$VENV_PY" -m streamlit run app.py --server.port="$PORT" --server.headless="$HEADLESS"
