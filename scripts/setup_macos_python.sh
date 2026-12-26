#!/usr/bin/env bash
set -euo pipefail

# One-click Python MPS sidecar environment setup for Apple Silicon macOS.
# Installs the exact dependencies required by scripts/koharu_layout.py into ~/manga-venv.

VENV_DIR="${HOME}/manga-venv"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[1/4] Checking Python 3..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Please install Python 3.10+ (e.g. brew install python@3.11)." >&2
  exit 1
fi
python3 --version

if [ ! -d "${VENV_DIR}" ]; then
  echo "[2/4] Creating virtual environment at ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
else
  echo "[2/4] Reusing existing virtual environment at ${VENV_DIR}..."
fi

VENV_PY="${VENV_DIR}/bin/python3"
if [ ! -x "${VENV_PY}" ]; then
  VENV_PY="${VENV_DIR}/bin/python"
fi

echo "[3/4] Installing Koharu/RoMa dependencies..."
"${VENV_PY}" -m pip install --upgrade pip
"${VENV_PY}" -m pip install \
  torch \
  torchvision \
  einops \
  rich \
  rfdetr \
  safetensors \
  opencv-python-headless

echo "[4/4] Verifying dependencies and MPS availability..."
LAYOUT_SCRIPT=""
for cand in \
  "${SCRIPT_DIR}/manga-remake-ui.app/Contents/Resources/scripts/koharu_layout.py" \
  "${SCRIPT_DIR}/manga-remake-ui.app/Contents/MacOS/scripts/koharu_layout.py" \
  "${SCRIPT_DIR}/koharu_layout.py" \
  "${SCRIPT_DIR}/scripts/koharu_layout.py" \
  "${SCRIPT_DIR}/../scripts/koharu_layout.py"
do
  if [ -f "${cand}" ]; then
    LAYOUT_SCRIPT="${cand}"
    break
  fi
done

if [ -n "${LAYOUT_SCRIPT}" ]; then
  echo "Using layout script: ${LAYOUT_SCRIPT}"
  "${VENV_PY}" -I -B -u "${LAYOUT_SCRIPT}" --check-deps
else
  echo "WARNING: koharu_layout.py not found next to this script; skipping --check-deps." >&2
fi

"${VENV_PY}" -c 'import torch; print("torch:", torch.__version__, "mps_available:", torch.backends.mps.is_available())'
echo "Done. manga-remake-ui will automatically detect ${VENV_PY}."
