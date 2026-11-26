"""CLI for managing local personal lexicon (stats, add, forget, export, import)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from engine.user_dict import UserLexicon  # noqa: E402


def default_user_lexicon_path() -> Path:
    cfg = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    return ROOT / cfg["paths"]["user_lexicon"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage local neural-ime personal lexicon")
    parser.add_argument("--path", type=Path, default=default_user_lexicon_path())
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats")
    p_add = sub.add_parser("add")
    p_add.add_argument("word")
    p_add.add_argument("pinyin", help="Space-separated full pinyin, e.g. 'ni xiang'")
    p_add.add_argument("--count", type=int, default=1)

    p_forget = sub.add_parser("forget")
    p_forget.add_argument("word")

    p_exp = sub.add_parser("export")
    p_exp.add_argument("out_tsv", type=Path)

    p_imp = sub.add_parser("import")
    p_imp.add_argument("in_tsv", type=Path)

    args = parser.parse_args()
    ul = UserLexicon(args.path)

    if args.cmd == "stats":
        print(json.dumps(ul.stats(), ensure_ascii=False, indent=2))
    elif args.cmd == "add":
        syls = tuple(args.pinyin.strip().lower().split())
        ul.record_commit(syls, args.word.strip(), count_delta=args.count)
        print(json.dumps({"status": "added", "stats": ul.stats()}, ensure_ascii=False, indent=2))
    elif args.cmd == "forget":
        res = ul.forget_word(args.word.strip())
        print(json.dumps({"status": "forgotten", **res, "stats": ul.stats()}, ensure_ascii=False, indent=2))
    elif args.cmd == "export":
        cnt = ul.export_tsv(args.out_tsv)
        print(json.dumps({"status": "exported", "count": cnt, "path": str(args.out_tsv)}, ensure_ascii=False, indent=2))
    elif args.cmd == "import":
        res = ul.import_tsv(args.in_tsv)
        print(json.dumps({"status": "imported", **res, "stats": ul.stats()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
