#!/usr/bin/env bash
# First-time macOS Terminal setup for Loxi-Edit on Modal
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== Loxi-Edit macOS First-Time Modal Setup ==="

# Prefer python3.12 / python3.13 / python3.11 (Modal 1.7+ requires Python 3.11+)
PYTHON_BIN=""
for candidate in python3.12 python3.13 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    VER=$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    MAJOR=$(echo "$VER" | cut -d. -f1)
    MINOR=$(echo "$VER" | cut -d. -f2)
    if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 11 ]; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.11+ is required for Modal 1.7+."
  echo "Install Python 3.12 from https://www.python.org/downloads/macos/ (universal2 .pkg)"
  echo "or run: brew install python@3.12"
  exit 1
fi

echo "Using $PYTHON_BIN ($($PYTHON_BIN --version))"

if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt

echo ""
echo "Opening browser to authenticate Modal..."
python -m modal token new

echo ""
echo "Pre-downloading Loxi-Edit weights to Modal Volume (one-time)..."
python -m modal run modal_app.py::download_weights

echo ""
echo "Setup complete! You can now launch the Loxi-Edit Desktop app."
