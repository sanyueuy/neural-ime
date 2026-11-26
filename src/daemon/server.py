"""Local AF_UNIX NDJSON daemon for NeuralIME.app.

Privacy & Security:
  - Listens ONLY on AF_UNIX socket `~/Library/Application Support/NeuralIME/engine.sock`
    (directory mode 0700, socket mode 0600). Zero AF_INET/AF_INET6 sockets.
  - Never logs user keystrokes, pinyin, or committed Chinese text.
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

from engine.decoder import NeuralPinyinDecoder  # noqa: E402
from engine.neural_lm import MLXCharLM  # noqa: E402
from engine.pinyin import PinyinSplitter  # noqa: E402
from engine.trie import ConstraintTrie  # noqa: E402
from engine.user_dict import UserLexicon  # noqa: E402

SOCKET_DIR = Path.home() / "Library" / "Application Support" / "NeuralIME"
SOCKET_PATH = SOCKET_DIR / "engine.sock"
SETTINGS_PATH = ROOT / "config" / "settings.json"
MODEL_PATH = ROOT / "models" / "neural_lm_distilled_mlx_q8.safetensors"


class NeuralIMEDaemon:
    def __init__(self) -> None:
        self.cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        self.trie = ConstraintTrie.from_mmap(ROOT / self.cfg["paths"]["lexicon_bin"])
        self.user_lexicon = UserLexicon(ROOT / self.cfg["paths"]["user_lexicon"])
        self.lm = MLXCharLM(MODEL_PATH)
        self.fuzzy = bool(self.cfg.get("fuzzy_pinyin", False))
        self.allow_jianpin = bool(self.cfg.get("allow_jianpin", True))
        self.decoder = self._make_decoder()
        self.lock = threading.Lock()
        self.last_activity = time.monotonic()
        self.running = True

        # Warm up M5 GPU kernels once on startup
        _ = self.decoder.decode_interactive("nihao", left_context="今天")
        mx.clear_cache()

    def _make_decoder(self) -> NeuralPinyinDecoder:
        splitter = PinyinSplitter(fuzzy=self.fuzzy, allow_jianpin=self.allow_jianpin)
        return NeuralPinyinDecoder(
            lm=self.lm,
            trie=self.trie,
            splitter=splitter,
            user_lexicon=self.user_lexicon,
            beam_size=5,
        )

    def handle_request(self, req: dict) -> dict:
        op = req.get("op", "")
        self.last_activity = time.monotonic()

        if op == "ping":
            return {"ok": True, "version": "0.4.0-p3"}

        if op == "llm_enhance":
            mode = str(req.get("mode", "fix"))
            text = str(req.get("text", ""))
            with self.lock:
                llm_cfg = self.cfg.get("llm", {})
                if not llm_cfg.get("enabled", False):
                    return {"ok": False, "reason": "disabled", "text": text}
                if not llm_cfg.get("tasks", {}).get(mode, False):
                    return {"ok": False, "reason": "task_disabled", "text": text}
                cfg_snap = json.loads(json.dumps(self.cfg))
            from llm.gemini_enhancer import enhance_text

            return enhance_text(
                mode=mode,
                text=text,
                cfg=cfg_snap,
                timeout_ms=req.get("timeout_ms"),
            )

        with self.lock:
            if op == "decode":
                pinyin = str(req.get("pinyin", ""))
                context = str(req.get("context", ""))
                fuzzy_req = req.get("fuzzy")
                if fuzzy_req is not None and bool(fuzzy_req) != self.fuzzy:
                    self.fuzzy = bool(fuzzy_req)
                    self.decoder = self._make_decoder()
                res = self.decoder.decode_interactive(pinyin, left_context=context)
                return {
                    "ok": True,
                    "cleaned": res.cleaned_pinyin,
                    "display_pinyin": res.display_pinyin,
                    "candidates": [
                        {
                            "text": c.text,
                            "consumed": c.consumed,
                            "syllables": list(c.syllables),
                            "is_full": c.is_full,
                        }
                        for c in res.candidates
                    ],
                }

            if op == "commit":
                syls = tuple(str(s) for s in req.get("syllables", []) if s)
                word = str(req.get("word", ""))
                if syls and word:
                    self.user_lexicon.record_commit(syls, word, count_delta=1, autosave=False)
                return {"ok": True}

            if op == "forget":
                word = str(req.get("word", ""))
                if word:
                    self.user_lexicon.forget_word(word, suppress_in_system=True, autosave=True)
                return {"ok": True}

            if op == "reload":
                self.cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                self.fuzzy = bool(self.cfg.get("fuzzy_pinyin", False))
                self.allow_jianpin = bool(self.cfg.get("allow_jianpin", True))
                try:
                    self.trie.close()
                except Exception:
                    pass
                self.trie = ConstraintTrie.from_mmap(ROOT / self.cfg["paths"]["lexicon_bin"])
                self.user_lexicon.load()
                self.decoder = self._make_decoder()
                return {"ok": True}

            if op == "llm_status":
                llm = self.cfg.get("llm", {})
                tasks = llm.get("tasks", {})
                return {
                    "ok": True,
                    "enabled": bool(llm.get("enabled", False)),
                    "model": str(llm.get("model", "gemini-3.8-flash")),
                    "fix": bool(tasks.get("fix", False)),
                    "polish": bool(tasks.get("polish", False)),
                    "translate": bool(tasks.get("translate", False)),
                }

            if op == "llm_set_config":
                llm = self.cfg.setdefault("llm", {})
                tasks = llm.setdefault("tasks", {"fix": False, "polish": False, "translate": False})
                if "enabled" in req and req["enabled"] is not None:
                    llm["enabled"] = bool(req["enabled"])
                for k in ("fix", "polish", "translate"):
                    if k in req and req[k] is not None:
                        tasks[k] = bool(req[k])
                tmp_cfg = SETTINGS_PATH.with_suffix(".json.tmp")
                tmp_cfg.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_cfg, SETTINGS_PATH)
                return {
                    "ok": True,
                    "enabled": bool(llm.get("enabled", False)),
                    "fix": bool(tasks.get("fix", False)),
                    "polish": bool(tasks.get("polish", False)),
                    "translate": bool(tasks.get("translate", False)),
                }

            return {"ok": False, "error": "unknown_op"}

    def maintenance_loop(self) -> None:
        while self.running:
            time.sleep(5.0)
            if not self.running:
                break
            with self.lock:
                self.user_lexicon.flush_if_dirty()
                if time.monotonic() - self.last_activity > 4.5:
                    mx.clear_cache()

    def serve(self) -> None:
        SOCKET_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(SOCKET_DIR, 0o700)
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(SOCKET_PATH))
        os.chmod(SOCKET_PATH, 0o600)
        srv.listen(16)
        srv.settimeout(1.0)

        def _stop(_sig: int, _frame) -> None:
            self.running = False

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        maint = threading.Thread(target=self.maintenance_loop, daemon=True)
        maint.start()
        print(f"[neural-ime-daemon] listening on {SOCKET_PATH}", flush=True)

        try:
            while self.running:
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
                t.start()
        finally:
            with self.lock:
                self.user_lexicon.flush_if_dirty()
            srv.close()
            if SOCKET_PATH.exists():
                SOCKET_PATH.unlink()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            f_in = conn.makefile("r", encoding="utf-8", errors="replace")
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    resp = self.handle_request(req)
                except Exception as exc:
                    resp = {"ok": False, "error": type(exc).__name__}
                payload = (json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                try:
                    conn.sendall(payload)
                except OSError:
                    break


if __name__ == "__main__":
    NeuralIMEDaemon().serve()
