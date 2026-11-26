#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Error: Neural IME requires Apple Silicon (arm64)." >&2
  exit 1
fi

echo "[1/4] Setting up Python virtual environment (.venv)..."
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$ROOT/.venv"
    uv pip install --python "$ROOT/.venv/bin/python" mlx safetensors numpy ime-utils
  else
    python3 -m venv "$ROOT/.venv"
    "$ROOT/.venv/bin/pip" install --upgrade pip
    "$ROOT/.venv/bin/pip" install mlx safetensors numpy ime-utils
  fi
fi

echo "[2/4] Preparing open-source Pinyin constraint lexicon (rime-ice)..."
if [[ ! -f "$ROOT/data/lexicon/lexicon.bin" ]]; then
  mkdir -p "$ROOT/data/raw_open"
  BASE_URL="https://raw.githubusercontent.com/iDvel/rime-ice/main/cn_dicts"
  for f in 8105.dict.yaml base.dict.yaml; do
    if [[ ! -f "$ROOT/data/raw_open/$f" ]]; then
      curl -fsSL "$BASE_URL/$f" -o "$ROOT/data/raw_open/$f"
    fi
  done
  "$ROOT/.venv/bin/python" "$ROOT/scripts/lexicon_cli.py" build
else
  echo "Found existing data/lexicon/lexicon.bin; skipping download."
fi

echo "[3/4] Building and installing NeuralIME.app + LaunchAgent daemon..."
bash "$ROOT/scripts/install_p2_ime.sh"

echo "[4/4] Quickstart complete!"
echo "Open System Settings -> Keyboard -> Input Sources -> '+' -> Chinese, Simplified -> 神经拼音"
