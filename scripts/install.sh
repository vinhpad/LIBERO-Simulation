#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3.10}"
VENV="${VENV:-$ROOT/.venv}"
LIBERO_DIR="${LIBERO_DIR:-$ROOT/third_party/LIBERO}"

command -v "$PYTHON" >/dev/null 2>&1 || PYTHON=python3.11
command -v "$PYTHON" >/dev/null 2>&1 || { echo "Cần Python 3.10 hoặc 3.11"; exit 1; }

if [ ! -d "$VENV" ]; then
  "$PYTHON" -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel

if [ ! -d "$LIBERO_DIR/.git" ]; then
  mkdir -p "$(dirname "$LIBERO_DIR")"
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
fi

python -m pip install -r "$ROOT/requirements.txt"
python -m pip install -e "$LIBERO_DIR" --no-deps --config-settings editable_mode=compat
python -m pip install -e "$ROOT" --no-deps

python "$VENV"/lib/python*/site-packages/robosuite/scripts/setup_macros.py >/dev/null 2>&1 || true

python -m libero_sim setup --dataset-dir "${LIBERO_DATASET_DIR:-$ROOT/datasets}"

echo
echo "Cài xong. Kích hoạt môi trường bằng: source $VENV/bin/activate"
