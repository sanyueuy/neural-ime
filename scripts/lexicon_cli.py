"""CLI for offline cell lexicon import, Doubao migration, and one-click rollback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from engine.lexicon_pipeline import build_lexicon_pipeline, rollback_lexicon  # noqa: E402

SUPPORTED_CELL_EXTS = {".scel", ".bdict", ".bcd", ".qcel", ".qpyd", ".uwl"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural IME P1 Lexicon Pipeline CLI")
    parser.add_argument("--settings", type=Path, default=ROOT / "config" / "settings.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--cell-files", nargs="*", type=Path, default=[])
    p_build.add_argument("--cell-dir", type=Path, default=None)
    p_build.add_argument("--import-doubao", action="store_true")
    p_build.add_argument(
        "--doubao-path",
        type=Path,
        default=Path.home() / "Library/Application Support/DoubaoIme/EngineUserDict/usr.dat",
    )

    sub.add_parser("rollback")
    sub.add_parser("report")

    args = parser.parse_args()
    if args.cmd == "build":
        cells = list(args.cell_files)
        if args.cell_dir and args.cell_dir.exists():
            for f in sorted(args.cell_dir.rglob("*")):
                if f.is_file() and f.suffix.lower() in SUPPORTED_CELL_EXTS:
                    cells.append(f)
        doubao = args.doubao_path if args.import_doubao else None
        rep = build_lexicon_pipeline(args.settings, cell_files=cells, doubao_usr_dat=doubao)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.cmd == "rollback":
        res = rollback_lexicon(args.settings)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "report":
        cfg = json.loads(args.settings.read_text(encoding="utf-8"))
        rp = ROOT / cfg["paths"]["import_report"]
        print(rp.read_text(encoding="utf-8") if rp.exists() else "{}")


if __name__ == "__main__":
    main()
