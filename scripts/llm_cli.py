"""CLI for configuring Keychain credentials, toggles, and viewing local Gemini audit stats."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm.gemini_enhancer import (  # noqa: E402
    USAGE_REPORT_PATH,
    get_keychain_secret,
    read_monthly_stats,
    set_keychain_secret,
)

SETTINGS_PATH = ROOT / "config" / "settings.json"


def _save_settings(cfg: dict) -> None:
    tmp = SETTINGS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, SETTINGS_PATH)


def main() -> None:
    ap = argparse.ArgumentParser(description="Neural IME Gemini CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_key = sub.add_parser("set-key")
    p_key.add_argument("api_key")

    p_vtx = sub.add_parser("set-vertex")
    p_vtx.add_argument("project_id")

    p_en = sub.add_parser("enable")
    p_en.add_argument("--fix", action="store_true")
    p_en.add_argument("--polish", action="store_true")
    p_en.add_argument("--translate", action="store_true")

    sub.add_parser("disable")
    sub.add_parser("status")
    sub.add_parser("stats")

    args = ap.parse_args()
    cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

    if args.cmd == "set-key":
        set_keychain_secret("api_key", args.api_key)
        print("Stored AI Studio API key in macOS Keychain.")
    elif args.cmd == "set-vertex":
        set_keychain_secret("vertex_project", args.project_id)
        print("Stored Vertex AI project ID in macOS Keychain.")
    elif args.cmd == "enable":
        cfg["llm"]["enabled"] = True
        if args.fix or args.polish or args.translate:
            if args.fix:
                cfg["llm"]["tasks"]["fix"] = True
            if args.polish:
                cfg["llm"]["tasks"]["polish"] = True
            if args.translate:
                cfg["llm"]["tasks"]["translate"] = True
        else:
            cfg["llm"]["tasks"] = {"fix": True, "polish": True, "translate": True}
        _save_settings(cfg)
        print(json.dumps(cfg["llm"], ensure_ascii=False, indent=2))
    elif args.cmd == "disable":
        cfg["llm"]["enabled"] = False
        cfg["llm"]["tasks"] = {"fix": False, "polish": False, "translate": False}
        _save_settings(cfg)
        print(json.dumps(cfg["llm"], ensure_ascii=False, indent=2))
    elif args.cmd == "status":
        print(json.dumps({
            "llm": cfg["llm"],
            "has_api_key": get_keychain_secret("api_key") is not None,
            "has_vertex_project": get_keychain_secret("vertex_project") is not None,
            "usage_report_path": str(USAGE_REPORT_PATH).replace(str(Path.home()), "~"),
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "stats":
        print(json.dumps(read_monthly_stats(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
