"""Local-only AF_UNIX offline ASR daemon (`~/Library/Application Support/NeuralIME/asr.sock`).

Zero IP sockets. Runs independently of NeuralIME.app so the typing IME holds zero
microphone permissions and zero idle voice memory. Releases cache after 5 min idle.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

SOCKET_DIR = Path.home() / "Library" / "Application Support" / "NeuralIME"
ASR_SOCKET_PATH = SOCKET_DIR / "asr.sock"
SETTINGS_PATH = ROOT / "config" / "settings.json"


class LocalASRDaemon:
    def __init__(self) -> None:
        self.cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        self.default_engine = self.cfg.get("asr", {}).get("default_engine", "wtlocal_mlx")
        self.wtl = None
        self.sv = None
        self.lock = threading.Lock()
        self.last_activity = time.monotonic()
        self.running = True

    def _get_wtl(self):
        if self.wtl is None:
            from asr.wtlocal_mlx import DEFAULT_WTL_DIR, WTLocalMLXModel

            if (DEFAULT_WTL_DIR / "dict.decoder.utf8.txt").is_file():
                self.wtl = WTLocalMLXModel(DEFAULT_WTL_DIR)
        return self.wtl

    def _get_sv(self):
        if self.sv is None:
            from asr.sensevoice_onnx import DEFAULT_SV_DIR, SenseVoiceONNXModel

            if (DEFAULT_SV_DIR / "model.int8.onnx").is_file():
                self.sv = SenseVoiceONNXModel(DEFAULT_SV_DIR)
        return self.sv

    def handle_request(self, req: dict) -> dict:
        op = req.get("op", "")
        self.last_activity = time.monotonic()
        if op == "ping":
            return {"ok": True, "default_engine": self.default_engine}

        if op == "transcribe_wav":
            wav_path = str(req.get("wav_path", ""))
            engines = req.get("engines") or [self.default_engine]
            results = []
            with self.lock:
                for eng in engines:
                    if eng == "wtlocal_mlx":
                        m = self._get_wtl()
                        if m is not None:
                            txt, lat = m.transcribe_wav(wav_path)
                            results.append({"engine": "wtlocal_mlx", "label": "WeType 离线 (M5 MLX)", "text": txt, "latency_ms": lat})
                    elif eng == "sensevoice_onnx":
                        m = self._get_sv()
                        if m is not None:
                            txt, lat = m.transcribe_wav(wav_path)
                            results.append({"engine": "sensevoice_onnx", "label": "SenseVoice-Small (Int8)", "text": txt, "latency_ms": lat})
            return {"ok": True, "results": results}

        return {"ok": False, "error": "unknown_op"}

    def _idle_watchdog(self) -> None:
        while self.running:
            time.sleep(10.0)
            if time.monotonic() - self.last_activity > 300.0:
                with self.lock:
                    self.wtl = None
                    self.sv = None
                    mx.clear_cache()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            f_in = conn.makefile("r", encoding="utf-8")
            for line in f_in:
                s = line.strip()
                if not s:
                    continue
                try:
                    req = json.loads(s)
                    resp = self.handle_request(req)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))

    def serve(self) -> None:
        SOCKET_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(SOCKET_DIR, 0o700)
        if ASR_SOCKET_PATH.exists():
            ASR_SOCKET_PATH.unlink()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(ASR_SOCKET_PATH))
        os.chmod(ASR_SOCKET_PATH, 0o600)
        srv.listen(8)
        srv.settimeout(1.0)

        def _stop(_sig: int, _frame) -> None:
            self.running = False

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        threading.Thread(target=self._idle_watchdog, daemon=True).start()
        print(f"[neural-asr-daemon] listening on {ASR_SOCKET_PATH}", flush=True)

        try:
            while self.running:
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()
        finally:
            if ASR_SOCKET_PATH.exists():
                ASR_SOCKET_PATH.unlink()


if __name__ == "__main__":
    LocalASRDaemon().serve()
