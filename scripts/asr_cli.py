"""CLI for downloading local offline ASR models and transcribing WAV files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from asr.sensevoice_onnx import DEFAULT_SV_DIR, SenseVoiceONNXModel, ensure_sensevoice_model  # noqa: E402
from asr.wtlocal_mlx import DEFAULT_WTL_DIR, WTLocalMLXModel, ensure_wtoffline_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Neural IME Offline ASR CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--all", action="store_true")
    p_setup.add_argument("--wtlocal", action="store_true")
    p_setup.add_argument("--sensevoice", action="store_true")

    p_tr = sub.add_parser("transcribe")
    p_tr.add_argument("wav")
    p_tr.add_argument("--engine", choices=["wtlocal_mlx", "sensevoice_onnx", "both"], default="both")

    args = ap.parse_args()
    if args.cmd == "setup":
        out = {}
        if args.all or args.wtlocal:
            p = ensure_wtoffline_model(DEFAULT_WTL_DIR)
            out["wtlocal_dir"] = str(p).replace(str(Path.home()), "~")
        if args.all or args.sensevoice:
            p = ensure_sensevoice_model(DEFAULT_SV_DIR)
            out["sensevoice_dir"] = str(p).replace(str(Path.home()), "~")
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.cmd == "transcribe":
        res = []
        if args.engine in ("wtlocal_mlx", "both"):
            m = WTLocalMLXModel(DEFAULT_WTL_DIR)
            txt, lat = m.transcribe_wav(args.wav)
            res.append({"engine": "wtlocal_mlx", "text": txt, "latency_ms": lat})
        if args.engine in ("sensevoice_onnx", "both"):
            m = SenseVoiceONNXModel(DEFAULT_SV_DIR)
            txt, lat = m.transcribe_wav(args.wav)
            res.append({"engine": "sensevoice_onnx", "text": txt, "latency_ms": lat})
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
