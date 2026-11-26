"""P0 Privacy, Offline & Native arm64 Verification Script."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_IMPORTS = {"socket", "urllib", "http", "requests", "httpx", "aiohttp", "subprocess"}


def check_ast_imports() -> list[str]:
    violations: list[str] = []
    for py_file in (ROOT / "src" / "engine").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"{py_file}: from {node.module} import ...")
    return violations


def check_arm64_binaries() -> dict:
    non_arm64: list[str] = []
    checked = 0
    for bin_file in (ROOT / ".venv").rglob("*"):
        if bin_file.suffix in (".so", ".dylib") and bin_file.is_file():
            checked += 1
            res = subprocess.run(["/usr/bin/lipo", "-archs", str(bin_file)], capture_output=True, text=True)
            if "arm64" not in res.stdout:
                non_arm64.append(f"{bin_file}: {res.stdout.strip()}")
    return {"checked_native_libs": checked, "non_arm64": non_arm64}


def check_sandbox_offline() -> dict:
    cmd = [
        "/usr/bin/sandbox-exec",
        "-p",
        "(version 1)(allow default)(deny network*)",
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / "benchmarks" / "run_p0_benchmark.py"),
        "--offline-check",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "returncode": res.returncode,
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
    }


def main() -> None:
    ast_violations = check_ast_imports()
    arm64_info = check_arm64_binaries()
    offline_info = check_sandbox_offline()

    report = {
        "ast_network_import_violations": ast_violations,
        "arm64_binary_check": arm64_info,
        "sandbox_deny_network_check": offline_info,
        "passed": (
            not ast_violations
            and not arm64_info["non_arm64"]
            and offline_info["returncode"] == 0
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
