"""P2 End-to-End Verification, Socket Audit, TIS Registration & M5 IPC Benchmark."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_BIN = Path.home() / "Library" / "Input Methods" / "NeuralIME.app" / "Contents" / "MacOS" / "NeuralIME"
APP_BUNDLE = Path.home() / "Library" / "Input Methods" / "NeuralIME.app"
SOCKET_PATH = Path.home() / "Library" / "Application Support" / "NeuralIME" / "engine.sock"


def wait_for_socket(timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if SOCKET_PATH.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(str(SOCKET_PATH))
                    s.sendall(b'{"op":"ping"}\n')
                    line = s.makefile("r").readline()
                    if line and json.loads(line).get("ok"):
                        return
            except OSError:
                pass
        time.sleep(0.25)
    raise TimeoutError(f"Daemon socket {SOCKET_PATH} did not become ready within {timeout_s}s")


def check_binary_and_sign() -> dict:
    lipo = subprocess.run(["/usr/bin/lipo", "-archs", str(APP_BIN)], capture_output=True, text=True, check=True)
    cs = subprocess.run(["/usr/bin/codesign", "--verify", "--verbose=2", str(APP_BUNDLE)], capture_output=True, text=True)
    return {
        "archs": lipo.stdout.strip(),
        "is_native_arm64": lipo.stdout.strip() == "arm64",
        "codesign_ok": cs.returncode == 0,
    }


def check_tis_registration() -> dict:
    res = subprocess.run(
        ["/usr/bin/swift", str(ROOT / "scripts" / "register_input_source.swift")],
        capture_output=True,
        text=True,
    )
    return {
        "stdout": res.stdout.strip().replace(str(Path.home()), "~"),
        "registered_and_enabled": "kTISPropertyInputSourceIsEnabled: true" in res.stdout,
    }


def check_daemon_sockets_and_footprint() -> dict:
    # Find daemon PID from lsof on engine.sock
    lsof_sock = subprocess.run(["/usr/sbin/lsof", "-t", str(SOCKET_PATH)], capture_output=True, text=True)
    pids = [p.strip() for p in lsof_sock.stdout.splitlines() if p.strip()]
    if not pids:
        raise RuntimeError("Could not find daemon PID holding engine.sock")
    pid = pids[0]

    lsof_all = subprocess.run(["/usr/sbin/lsof", "-nP", "-p", pid], capture_output=True, text=True)
    ip_lines = [
        ln for ln in lsof_all.stdout.splitlines()
        if any(tok in ln for tok in ("IPv4", "IPv6", "TCP", "UDP"))
    ]
    sock_mode = oct(os.stat(SOCKET_PATH).st_mode & 0o777)

    fp = subprocess.run(["/usr/bin/footprint", pid], capture_output=True, text=True)
    m = re.search(r"phys_footprint:\s*([\d.]+)\s*(MB|KB|GB)", fp.stdout)
    fp_mb = None
    if m:
        val, unit = float(m.group(1)), m.group(2)
        fp_mb = round(val / 1024.0 if unit == "KB" else (val * 1024.0 if unit == "GB" else val), 2)

    return {
        "daemon_pid": int(pid),
        "socket_mode": sock_mode,
        "ip_socket_count": len(ip_lines),
        "ip_sockets": ip_lines,
        "phys_footprint_mb": fp_mb,
    }


def benchmark_ipc_decode() -> dict:
    queries = [
        ("1_syl", "ni", ""),
        ("2_syl", "nihao", ""),
        ("4_syl", "shenjingwang", ""),
        ("12_syl", "nixiangchulaidemoxingkeyiyunxingma", ""),
    ]
    results = {}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(SOCKET_PATH))
        f_in = s.makefile("r", encoding="utf-8")
        # Warmup
        s.sendall(b'{"op":"decode","pinyin":"nihao","context":""}\n')
        _ = f_in.readline()

        for label, py, ctx in queries:
            lats = []
            top1 = ""
            has_prefix = False
            for _ in range(15):
                req = json.dumps({"op": "decode", "pinyin": py, "context": ctx}) + "\n"
                t0 = time.perf_counter()
                s.sendall(req.encode("utf-8"))
                resp = json.loads(f_in.readline())
                lats.append((time.perf_counter() - t0) * 1000.0)
                if resp.get("candidates"):
                    top1 = resp["candidates"][0]["text"]
                    has_prefix = any(not c["is_full"] for c in resp["candidates"])
            lats.sort()
            results[label] = {
                "p50_ms": round(lats[len(lats) // 2], 2),
                "p95_ms": round(lats[int(len(lats) * 0.95)], 2),
                "top1": top1,
                "has_prefix_candidates": has_prefix,
            }
    return results


def main() -> None:
    wait_for_socket()
    bin_info = check_binary_and_sign()
    tis_info = check_tis_registration()
    daemon_info = check_daemon_sockets_and_footprint()
    ipc_bench = benchmark_ipc_decode()

    report = {
        "binary_and_sign": bin_info,
        "tis_registration": tis_info,
        "daemon_audit": daemon_info,
        "ipc_latency_benchmark": ipc_bench,
        "doubao_reference_mb": 148.0,
    }
    out = ROOT / "benchmarks" / "p2_results.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    assert bin_info["is_native_arm64"], "Binary must be native arm64"
    assert bin_info["codesign_ok"], "Codesign verification failed"
    assert tis_info["registered_and_enabled"], "Input source not registered/enabled"
    assert daemon_info["ip_socket_count"] == 0, f"Found unexpected IP sockets: {daemon_info['ip_sockets']}"


if __name__ == "__main__":
    main()
