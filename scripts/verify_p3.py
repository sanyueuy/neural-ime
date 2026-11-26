"""P3 End-to-End Verification:
  A. gemini-3.8-flash Default OFF & Zero-Request Audit
  B. gemini-3.8-flash Live Fix / Polish / Translate + Timeout Degradation + Local Audit Ledger
  C. Dual-Engine Offline ASR Head-to-Head under sandbox-exec (deny network*)
  D. Native arm64 Builds + verify_p0_privacy.py + verify_p2.py + Zero-PII Check
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm.gemini_enhancer import (  # noqa: E402
    AUDIT_LOG_PATH,
    USAGE_REPORT_PATH,
    enhance_text,
    read_monthly_stats,
)

SETTINGS_PATH = ROOT / "config" / "settings.json"
SOCKET_PATH = Path.home() / "Library" / "Application Support" / "NeuralIME" / "engine.sock"


def _save_settings(cfg: dict) -> None:
    tmp = SETTINGS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, SETTINGS_PATH)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def _norm_zh(s: str) -> str:
    return re.sub(r"[\s，。？！、,.?!\"'‘’“”]", "", s)


def check_a_default_off() -> dict:
    cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    assert cfg["llm"]["enabled"] is False, "llm.enabled must default to false"
    assert not any(cfg["llm"]["tasks"].values()), "all llm tasks must default to false"

    res = enhance_text("fix", "今天我们去公圆散步。", cfg)
    assert res["ok"] is False and res["reason"] == "disabled"

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(SOCKET_PATH))
        s.sendall(b'{"op":"llm_enhance","mode":"fix","text":"\xe4\xbb\x8a\xe5\xa4\xa9\xe5\x8e\xbb\xe5\x85\xac\xe5\x9c\x86"}\n')
        d_resp = json.loads(s.makefile("r").readline())
    assert d_resp["ok"] is False and d_resp["reason"] == "disabled"
    return {"settings_default_off": True, "daemon_blocked_when_off": True}


def check_b_gemini_live() -> dict:
    cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    orig_cfg = json.loads(json.dumps(cfg))
    try:
        cfg["llm"]["enabled"] = True
        cfg["llm"]["tasks"] = {"fix": True, "polish": True, "translate": True}
        _save_settings(cfg)

        fix_in = "今天我们去公圆散步，顺便买点水国。"
        fix_res = enhance_text("fix", fix_in, cfg, timeout_ms=8000)

        pol_in = "这个功能其实还挺好用的，就是希望速度能更快一点。"
        pol_res = enhance_text("polish", pol_in, cfg, timeout_ms=8000)

        tr_in = "这是一个完全离线运行的纯神经网络中文输入法。"
        tr_res = enhance_text("translate", tr_in, cfg, timeout_ms=8000)

        # Timeout fallback check (20ms timeout must degrade silently without raising)
        to_res = enhance_text("fix", fix_in, cfg, timeout_ms=20)

        stats = read_monthly_stats()
        audit_mode = oct(os.stat(AUDIT_LOG_PATH).st_mode & 0o777) if AUDIT_LOG_PATH.exists() else None
        report_mode = oct(os.stat(USAGE_REPORT_PATH).st_mode & 0o777) if USAGE_REPORT_PATH.exists() else None

        assert fix_res["ok"] and "公园" in fix_res["text"] and "水果" in fix_res["text"], f"fix failed: {fix_res}"
        assert pol_res["ok"] and len(pol_res["text"]) >= 6, f"polish failed: {pol_res}"
        assert tr_res["ok"] and any("a" <= c.lower() <= "z" for c in tr_res["text"]), f"translate failed: {tr_res}"
        assert to_res["ok"] is False and to_res["text"] == fix_in, f"timeout fallback failed: {to_res}"
        assert audit_mode == "0o600" and report_mode == "0o600"
        return {
            "fix": {"in": fix_in, "out": fix_res["text"], "lat_ms": fix_res["latency_ms"]},
            "polish": {"in": pol_in, "out": pol_res["text"], "lat_ms": pol_res["latency_ms"]},
            "translate": {"in": tr_in, "out": tr_res["text"], "lat_ms": tr_res["latency_ms"]},
            "timeout_fallback": {"ok": to_res["ok"], "reason": to_res["reason"], "lat_ms": to_res["latency_ms"]},
            "audit_log_mode": audit_mode,
            "usage_report_mode": report_mode,
            "monthly_calls": stats["calls"],
            "monthly_total_tokens": stats["input_tokens"] + stats["output_tokens"],
        }
    finally:
        _save_settings(orig_cfg)


def check_c_offline_asr_benchmark() -> dict:
    samples = [
        ("今天天气真不错，我们去公园散步吧。", "Reed (中文（中国大陆）)"),
        ("人工智能大模型可以在本地离线运行。", "Flo (中文（中国大陆）)"),
        ("请帮我把这段文字稍微润色一下。", "Reed (中文（中国大陆）)"),
        ("苹果芯片的统一内存架构非常适合端侧推理。", "Flo (中文（中国大陆）)"),
        ("下午三点半我们在会议室讨论输入法架构。", "Reed (中文（中国大陆）)"),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        manifest = []
        for idx, (txt, voice) in enumerate(samples):
            aiff = td_p / f"s{idx}.aiff"
            wav = td_p / f"s{idx}.wav"
            subprocess.run(["/usr/bin/say", "-v", voice, "-o", str(aiff), txt], check=True)
            subprocess.run(
                ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
                check=True,
            )
            manifest.append({"wav": str(wav), "ref": txt})
        m_path = td_p / "manifest.json"
        m_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        runner_code = f"""
import json, sys, wave
sys.path.insert(0, "{ROOT / 'src'}")
from asr.wtlocal_mlx import DEFAULT_WTL_DIR, WTLocalMLXModel
from asr.sensevoice_onnx import DEFAULT_SV_DIR, SenseVoiceONNXModel

samples = json.loads(open("{m_path}").read())
wtl = WTLocalMLXModel(DEFAULT_WTL_DIR)
sv = SenseVoiceONNXModel(DEFAULT_SV_DIR)
# Warmup both
_ = wtl.transcribe_wav(samples[0]["wav"])
_ = sv.transcribe_wav(samples[0]["wav"])

out = {{"wtlocal_mlx": [], "sensevoice_onnx": []}}
for item in samples:
    with wave.open(item["wav"], "rb") as wf:
        dur_s = wf.getnframes() / 16000.0
    t_w, l_w = wtl.transcribe_wav(item["wav"])
    t_s, l_s = sv.transcribe_wav(item["wav"])
    out["wtlocal_mlx"].append({{"ref": item["ref"], "hyp": t_w, "lat_ms": l_w, "dur_s": round(dur_s, 2)}})
    out["sensevoice_onnx"].append({{"ref": item["ref"], "hyp": t_s, "lat_ms": l_s, "dur_s": round(dur_s, 2)}})
print(json.dumps(out, ensure_ascii=False))
"""
        res = subprocess.run(
            [
                "/usr/bin/sandbox-exec",
                "-p",
                "(version 1)(allow default)(deny network*)",
                str(ROOT / ".venv" / "bin" / "python"),
                "-c",
                runner_code,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        raw = json.loads(res.stdout.strip().splitlines()[-1])

    summary = {}
    for eng, rows in raw.items():
        total_err = 0
        total_ref = 0
        lats = []
        rtfs = []
        for r in rows:
            ref_n = _norm_zh(r["ref"])
            hyp_n = _norm_zh(r["hyp"])
            total_err += _levenshtein(ref_n, hyp_n)
            total_ref += len(ref_n)
            lats.append(r["lat_ms"])
            rtfs.append((r["lat_ms"] / 1000.0) / max(0.1, r["dur_s"]))
        lats.sort()
        summary[eng] = {
            "cer_pct": round(total_err / max(1, total_ref) * 100.0, 2),
            "p50_ms": round(lats[len(lats) // 2], 2),
            "mean_ms": round(sum(lats) / len(lats), 2),
            "mean_rtf": round(sum(rtfs) / len(rtfs), 4),
            "samples": rows,
        }

    # Select winner by lowest CER (tie-breaker: lowest mean_ms)
    winner = min(summary.keys(), key=lambda k: (summary[k]["cer_pct"], summary[k]["mean_ms"]))
    cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    cfg["asr"]["default_engine"] = winner
    _save_settings(cfg)
    return {"sandbox_deny_network_passed": True, "winner": winner, "engines": summary}


def main() -> None:
    rep_a = check_a_default_off()
    rep_b = check_b_gemini_live()
    rep_c = check_c_offline_asr_benchmark()

    # Check D: native arm64 builds, tests, privacy & P2 checks
    subprocess.run(["swift", "run", "NeuralIMETestRunner"], cwd=str(ROOT / "macos"), check=True)
    subprocess.run(["swift", "build", "-c", "release", "--arch", "arm64", "--product", "NeuralVoice"], cwd=str(ROOT / "macos"), check=True)
    subprocess.run(["bash", str(ROOT / "scripts" / "install_p2_ime.sh")], check=True)
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "verify_p0_privacy.py")], check=True)
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "verify_p2.py")], check=True)

    report = {
        "check_a_default_off": rep_a,
        "check_b_gemini_live": rep_b,
        "check_c_offline_asr_benchmark": rep_c,
        "check_d_builds_and_privacy": "ALL_PASSED",
    }
    out_p = ROOT / "benchmarks" / "p3_results.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
