#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOCK="$HOME/Library/Application Support/NeuralIME/asr.sock"

if ! "$ROOT/.venv/bin/python" -c "import socket,json; s=socket.socket(socket.AF_UNIX); s.settimeout(1.0); s.connect('$SOCK'); s.sendall(b'{\"op\":\"ping\"}\n'); assert json.loads(s.makefile().readline()).get('ok')" 2>/dev/null; then
  nohup "$ROOT/.venv/bin/python" "$ROOT/src/asr/asr_daemon.py" >/tmp/neural_asr_daemon.log 2>&1 &
  sleep 1
fi

cd "$ROOT/macos"
swift build -c release --arch arm64 --product NeuralVoice
BIN_DIR=$(swift build -c release --arch arm64 --show-bin-path)
exec "$BIN_DIR/NeuralVoice"
