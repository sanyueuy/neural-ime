"""Compile rime-ice raw YAML dictionaries into a zero-copy mmap binary lexicon.

Builds `data/lexicon/lexicon.bin` with two sorted UTF-8 tables:
  1. Exact Full-Pinyin table ("shi li" -> "实力\\t势力\\t事例\\t视力\\t示例...")
  2. Jianpin 1-letter initial table ("r g z n" -> "人工智能...", "d" -> "的\\t地...")
No N-gram statistical language model is used; ranking is 100% neural.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_open"
OUT_TSV = ROOT / "data" / "lexicon" / "bootstrap_pinyin.tsv"
OUT_BIN = ROOT / "data" / "lexicon" / "lexicon.bin"
MANIFEST = ROOT / "data" / "lexicon" / "MANIFEST.json"

MAGIC = b"NIMELEX1"


def parse_rime_dict(path: Path) -> list[tuple[str, str, int]]:
    entries: list[tuple[str, str, int]] = []
    in_body = False
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip()
            pinyin = " ".join(parts[1].strip().split())
            if not word or not pinyin:
                continue
            if not all("\u4e00" <= ch <= "\u9fff" for ch in word):
                continue
            weight = 0
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = 0
            entries.append((word, pinyin, weight))
    return entries


def encode_sorted_table(records: list[tuple[bytes, bytes]]) -> bytes:
    """Serialize sorted (key, value) pairs as:
    [u32 count][u32[count+1] offsets relative to data_start][contiguous key\\0value bytes].
    """
    records.sort(key=lambda kv: kv[0])
    count = len(records)
    chunks: list[bytes] = []
    offsets: list[int] = [0]
    cur = 0
    for k, v in records:
        rec = k + b"\x00" + v
        chunks.append(rec)
        cur += len(rec)
        offsets.append(cur)
    header = struct.pack("<I", count) + struct.pack(f"<{count + 1}I", *offsets)
    return header + b"".join(chunks)


def main() -> None:
    src_8105 = RAW_DIR / "8105.dict.yaml"
    src_base = RAW_DIR / "base.dict.yaml"
    if not src_8105.exists() or not src_base.exists():
        raise FileNotFoundError("Missing rime-ice raw dicts in data/raw_open/")

    grouped: dict[str, dict[str, int]] = defaultdict(dict)
    for src in (src_8105, src_base):
        for word, pinyin, weight in parse_rime_dict(src):
            prev = grouped[pinyin].get(word, -1)
            if weight > prev:
                grouped[pinyin][word] = weight

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    exact_records: list[tuple[bytes, bytes]] = []
    jianpin_buckets: dict[str, dict[str, int]] = defaultdict(dict)
    total_words = 0

    with OUT_TSV.open("w", encoding="utf-8") as out:
        out.write("# Pure constraint Pinyin lexicon (word\\tpinyin). No N-gram weights.\n")
        for pinyin in sorted(grouped.keys()):
            words = sorted(grouped[pinyin].items(), key=lambda kv: (-kv[1], kv[0]))
            syls = pinyin.split(" ")
            limit = 64 if len(syls) == 1 else 48
            top_words = words[:limit]
            for word, w in top_words:
                out.write(f"{word}\t{pinyin}\n")
                total_words += 1
            exact_records.append(
                (pinyin.encode("utf-8"), "\t".join(w for w, _ in top_words).encode("utf-8"))
            )

            # Build 1-letter Jianpin index for 1..6 char entries
            if 1 <= len(syls) <= 6:
                jp_key = " ".join(s[0] for s in syls if s)
                for word, w in top_words[:12]:
                    prev_w = jianpin_buckets[jp_key].get(word, -1)
                    if w > prev_w:
                        jianpin_buckets[jp_key][word] = w

    jianpin_records: list[tuple[bytes, bytes]] = []
    for jp_key, wmap in jianpin_buckets.items():
        cap = 8 if " " not in jp_key else 24
        sorted_w = sorted(wmap.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
        jianpin_records.append(
            (jp_key.encode("utf-8"), "\t".join(w for w, _ in sorted_w).encode("utf-8"))
        )

    t1 = encode_sorted_table(exact_records)
    t2 = encode_sorted_table(jianpin_records)
    # Header: MAGIC (8B) + u64 t1_offset + u64 t1_len + u64 t2_offset + u64 t2_len
    hdr_size = 8 + 4 * 8
    t1_off = hdr_size
    t2_off = t1_off + len(t1)
    header = MAGIC + struct.pack("<4Q", t1_off, len(t1), t2_off, len(t2))
    OUT_BIN.write_bytes(header + t1 + t2)

    manifest = {
        "source": "iDvel/rime-ice (8105.dict.yaml + base.dict.yaml)",
        "license": "GPL-3.0",
        "output_tsv": str(OUT_TSV.relative_to(ROOT)),
        "output_bin": str(OUT_BIN.relative_to(ROOT)),
        "bin_bytes": OUT_BIN.stat().st_size,
        "unique_pinyin_keys": len(exact_records),
        "unique_jianpin_keys": len(jianpin_records),
        "total_entries": total_words,
        "bin_sha256": hashlib.sha256(OUT_BIN.read_bytes()).hexdigest(),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
