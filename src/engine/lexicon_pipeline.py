"""Offline lexicon pipeline: cell lexicons (.scel/.bdict/.qcel/.qpyd/.uwl),
Doubao usr.dat read-only migration, deduplication, anti-pollution normalization,
backup, and one-click rollback.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .pinyin import PinyinSplitter, VALID_SYLLABLES
from .user_dict import UserLexicon

MAGIC = b"NIMELEX2"
ROOT = Path(__file__).resolve().parent.parent.parent


def _compute_tier(word_len: int, raw_wt: int) -> int:
    """Bucket dictionary frequency into 1-digit tier (0=common .. 3=rare)."""
    if word_len == 1:
        if raw_wt >= 20000:
            return 0
        if raw_wt >= 2000:
            return 1
        if raw_wt >= 150:
            return 2
        return 3
    if raw_wt >= 15000:
        return 0
    if raw_wt >= 4500:
        return 1
    if raw_wt >= 500:
        return 2
    return 3


def _is_pure_cjk(word: str) -> bool:
    return 1 <= len(word) <= 12 and all("\u4e00" <= ch <= "\u9fff" for ch in word)


def _dp_segment_exact_len(raw_ascii: str, target_len: int, splitter: PinyinSplitter) -> tuple[str, ...] | None:
    """Find a Full-Pinyin segmentation of `raw_ascii` with exact syllable count == target_len."""
    cleaned, edges = splitter.build_lattice(raw_ascii)
    n = len(cleaned)
    if n == 0:
        return None
    # dp[pos] = dict[syllable_count, list[str]]
    dp: list[dict[int, list[str]]] = [{} for _ in range(n + 1)]
    dp[0][0] = []
    for i in range(n):
        if not dp[i]:
            continue
        for e in edges[i]:
            if e.is_jianpin:
                continue
            for cnt, segs in dp[i].items():
                nc = cnt + 1
                if nc <= target_len and nc not in dp[e.end]:
                    dp[e.end][nc] = segs + [e.token]
    res = dp[n].get(target_len)
    return tuple(res) if res is not None else None


def clean_and_segment_entry(
    word: str,
    raw_pinyin: str,
    splitter: PinyinSplitter,
) -> tuple[str, tuple[str, ...]] | None:
    word = word.strip()
    if not _is_pure_cjk(word):
        return None

    py_clean = raw_pinyin.strip().lower().replace("u:", "v").replace("ü", "v")
    if not py_clean:
        return None

    if " " in py_clean or "'" in py_clean or "," in py_clean:
        parts = [p for p in py_clean.replace(",", " ").replace("'", " ").split() if p]
        if len(parts) == len(word) and all(p in VALID_SYLLABLES for p in parts):
            return word, tuple(parts)
        py_joined = "".join(parts)
    else:
        py_joined = py_clean

    if not py_joined.isalpha():
        return None
    syls = _dp_segment_exact_len(py_joined, len(word), splitter)
    if syls is None:
        return None
    return word, syls


def parse_rime_dict(path: Path) -> tuple[list[tuple[str, tuple[str, ...], int]], dict[str, int]]:
    entries: list[tuple[str, tuple[str, ...], int]] = []
    in_body = False
    raw_count = 0
    rejected = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            raw_count += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                rejected += 1
                continue
            word = parts[0].strip()
            syls = tuple(parts[1].strip().split())
            if not _is_pure_cjk(word) or len(syls) != len(word) or not all(x in VALID_SYLLABLES for x in syls):
                rejected += 1
                continue
            weight = 0
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = 0
            entries.append((word, syls, weight))
    return entries, {
        "raw_count": raw_count,
        "accepted_count": len(entries),
        "rejected_count": rejected,
    }


def parse_cell_file(path: Path, splitter: PinyinSplitter) -> tuple[list[tuple[str, tuple[str, ...], int]], dict]:
    from ime_utils.parser.baidu import BaiduParser
    from ime_utils.parser.huayu import HuayuParser
    from ime_utils.parser.qq import QQParser, QQV1Parser
    from ime_utils.parser.sogou import SogouParser

    ext = path.suffix.lower()
    if ext == ".scel":
        parser = SogouParser()
    elif ext in (".bdict", ".bcd"):
        parser = BaiduParser()
    elif ext == ".qcel":
        parser = QQParser()
    elif ext == ".qpyd":
        parser = QQV1Parser()
    elif ext == ".uwl":
        parser = HuayuParser()
    else:
        raise ValueError(f"Unsupported cell lexicon extension: {ext}")

    ok = parser.parse(str(path))
    if not ok:
        raise RuntimeError(f"Failed to parse cell lexicon: {path.name}")
    data = parser.export_data()
    raw_words = data.get("words", []) if isinstance(data, dict) else []

    entries: list[tuple[str, tuple[str, ...], int]] = []
    seen_local: set[tuple[str, tuple[str, ...]]] = set()
    dup_local = 0
    rejected = 0

    for row in raw_words:
        parts = row.split("\t") if isinstance(row, str) else []
        if len(parts) < 2:
            rejected += 1
            continue
        word_raw, py_raw = parts[0], parts[1]
        freq = 10
        if len(parts) >= 3:
            try:
                freq = int(parts[2])
            except ValueError:
                freq = 10
        cleaned = clean_and_segment_entry(word_raw, py_raw, splitter)
        if cleaned is None:
            rejected += 1
            continue
        w, syls = cleaned
        if (w, syls) in seen_local:
            dup_local += 1
            continue
        seen_local.add((w, syls))
        # Anti-pollution cap: cell lexicon entries capped to [1, 50]
        norm_weight = max(1, min(50, freq if freq <= 50 else 25))
        entries.append((w, syls, norm_weight))

    report = {
        "source_name": path.name,
        "format": ext.lstrip("."),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "raw_count": len(raw_words),
        "accepted_count": len(entries),
        "duplicate_count": dup_local,
        "rejected_count": rejected,
    }
    return entries, report


def parse_doubao_usr_dat(
    path: Path,
    splitter: PinyinSplitter,
) -> tuple[list[tuple[str, str, int, int]], dict]:
    """Read-only parser for DoubaoIme `EngineUserDict/usr.dat`.

    Returns (records: [(word, space_pinyin, norm_count, ptime)], redacted_stats).
    """
    data = path.read_bytes()
    if len(data) < 64:
        raise ValueError("usr.dat too small")
    hdr = struct.unpack_from("<16I", data[:64])
    slot_off, nslot, used, val_off, val_size = hdr[6], hdr[8], hdr[9], hdr[10], hdr[11]
    slots = struct.unpack_from(f"<{nslot}I", data, slot_off)

    def dec_b(b: int) -> int:
        return (((b >> 5) | ((b << 3) & 0xFF)) & 0xFF) ^ 0xA5

    def dec_u16(buf: bytes) -> str:
        return "".join(
            chr((((c >> 9) | ((c << 7) & 0xFFFF)) & 0xFFFF) ^ 0x65C9)
            for (c,) in struct.iter_unpack("<H", buf[: len(buf) // 2 * 2])
        )

    records: list[tuple[str, str, int, int]] = []
    seen: set[tuple[str, str]] = set()
    raw_slots = 0
    dups = 0
    rejected = 0

    for off in slots:
        if off == 0 or off >= val_size:
            continue
        blob = data[val_off + off :]
        if len(blob) < 0x16:
            continue
        raw_slots += 1
        freq, ptime, _stamp, _flags = struct.unpack_from("<4I", blob, 0)
        sl = struct.unpack_from("<H", blob, 16)[0]
        if sl == 0 or sl % 2 != 0 or 0x14 + sl > len(blob):
            rejected += 1
            continue
        plen = struct.unpack_from("<H", blob, 0x12 + sl)[0]
        payload = blob[0x14 + sl : 0x14 + sl + plen]
        if len(payload) < 4:
            rejected += 1
            continue
        pyl = struct.unpack_from("<H", payload, 0)[0]
        if 2 + pyl + 2 > len(payload):
            rejected += 1
            continue
        py_raw = bytes(dec_b(b) for b in payload[2 : 2 + pyl]).decode("utf-8", "replace")
        wn = struct.unpack_from("<H", payload, 2 + pyl)[0]
        word_raw = dec_u16(payload[2 + pyl + 2 : 2 + pyl + 2 + wn * 2])

        cleaned = clean_and_segment_entry(word_raw, py_raw, splitter)
        if cleaned is None:
            rejected += 1
            continue
        w, syls = cleaned
        py_space = " ".join(syls)
        if (w, py_space) in seen:
            dups += 1
            continue
        seen.add((w, py_space))
        norm_cnt = max(1, min(50, int(freq)))
        records.append((w, py_space, norm_cnt, int(ptime)))

    stats = {
        "source_name": "DoubaoIme/usr.dat (read-only)",
        "sha256": hashlib.sha256(data).hexdigest(),
        "header_used": int(used),
        "raw_count": raw_slots,
        "accepted_count": len(records),
        "duplicate_count": dups,
        "rejected_count": rejected,
    }
    return records, stats


def _encode_sorted_table(records: list[tuple[bytes, bytes]]) -> bytes:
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


def build_lexicon_pipeline(
    settings_path: Path,
    cell_files: list[Path] | None = None,
    doubao_usr_dat: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    out_bin = ROOT / cfg["paths"]["lexicon_bin"]
    backups_dir = ROOT / cfg["paths"]["lexicon_backups_dir"]
    report_path = ROOT / cfg["paths"]["import_report"]
    user_lex_path = ROOT / cfg["paths"]["user_lexicon"]
    doubao_tsv_path = ROOT / cfg["paths"]["doubao_imported_tsv"]

    splitter = PinyinSplitter(fuzzy=False, allow_jianpin=False)
    grouped: dict[str, dict[str, int]] = defaultdict(dict)
    source_reports: list[dict] = []
    global_dups = 0

    # 1. Base rime-ice dictionaries (filter archaic secondary polyphones, preserve real weights)
    for raw_name in ("8105.dict.yaml", "base.dict.yaml"):
        raw_p = ROOT / "data" / "raw_open" / raw_name
        if not raw_p.exists():
            continue
        entries, r_stats = parse_rime_dict(raw_p)
        max_char_wt: dict[str, int] = {}
        if raw_name == "8105.dict.yaml":
            for w, _, wt in entries:
                if len(w) == 1 and wt > max_char_wt.get(w, 0):
                    max_char_wt[w] = wt

        dups = 0
        archaic_dropped = 0
        for w, syls, wt in entries:
            if (
                raw_name == "8105.dict.yaml"
                and len(w) == 1
                and max_char_wt.get(w, 0) >= 1000
                and (wt <= 5 or wt < 0.0005 * max_char_wt[w])
            ):
                archaic_dropped += 1
                continue
            py = " ".join(syls)
            if w in grouped[py]:
                dups += 1
            if wt > grouped[py].get(w, -1):
                grouped[py][w] = wt
        global_dups += dups
        source_reports.append({
            "source_name": raw_name,
            "format": "rime_yaml",
            "sha256": hashlib.sha256(raw_p.read_bytes()).hexdigest(),
            "raw_count": r_stats["raw_count"],
            "accepted_count": r_stats["accepted_count"] - archaic_dropped,
            "duplicate_count": dups,
            "rejected_count": r_stats["rejected_count"] + archaic_dropped,
        })

    # 2. Cell lexicons (.scel / .bdict / .qcel / .qpyd / .uwl)
    for cf in cell_files or []:
        entries, c_rep = parse_cell_file(cf, splitter)
        cross_dups = 0
        for w, syls, wt in entries:
            py = " ".join(syls)
            eff_wt = wt if wt > 0 else 800
            if w in grouped[py]:
                cross_dups += 1
            if eff_wt > grouped[py].get(w, -1):
                grouped[py][w] = eff_wt
        c_rep["duplicate_count"] += cross_dups
        global_dups += cross_dups
        source_reports.append(c_rep)

    # 3. Backup existing lexicon.bin before atomic replacement
    previous_backup_path = None
    if out_bin.exists():
        backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak = backups_dir / f"lexicon_{stamp}.bin"
        shutil.copy2(out_bin, bak)
        previous_backup_path = str(bak.relative_to(ROOT))
        # Prune older backups, keeping latest 5
        old_baks = sorted(backups_dir.glob("lexicon_*.bin"))
        for old in old_baks[:-5]:
            old.unlink(missing_ok=True)

    # 4. Compile binary mmap tables
    exact_records: list[tuple[bytes, bytes]] = []
    jianpin_buckets: dict[str, dict[str, int]] = defaultdict(dict)
    total_entries = 0

    for py in sorted(grouped.keys()):
        words = sorted(grouped[py].items(), key=lambda kv: (-kv[1], kv[0]))
        syls = py.split(" ")
        limit = 48 if len(syls) == 1 else 32
        top_words = words[:limit]
        total_entries += len(top_words)
        exact_records.append(
            (
                py.encode("utf-8"),
                "\t".join(f"{_compute_tier(len(w), wt)}{w}" for w, wt in top_words).encode("utf-8"),
            )
        )
        if 1 <= len(syls) <= 6:
            jp_key = " ".join(s[0] for s in syls if s)
            jp_min_wt = 2000 if len(syls) == 1 else 4500
            for w, wt in top_words[:10]:
                if wt >= jp_min_wt and wt > jianpin_buckets[jp_key].get(w, -1):
                    jianpin_buckets[jp_key][w] = wt

    jianpin_records: list[tuple[bytes, bytes]] = []
    for jp_key, wmap in jianpin_buckets.items():
        cap = 8 if " " not in jp_key else 24
        sorted_w = sorted(wmap.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
        jianpin_records.append(
            (
                jp_key.encode("utf-8"),
                "\t".join(f"{_compute_tier(len(w), wt)}{w}" for w, wt in sorted_w).encode("utf-8"),
            )
        )

    t1 = _encode_sorted_table(exact_records)
    t2 = _encode_sorted_table(jianpin_records)
    hdr_size = 8 + 4 * 8
    header = MAGIC + struct.pack("<4Q", hdr_size, len(t1), hdr_size + len(t1), len(t2))

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    tmp_bin.write_bytes(header + t1 + t2)
    os.replace(tmp_bin, out_bin)

    # 5. Optional Doubao usr.dat read-only personal migration (stored strictly in data/user/)
    doubao_report = None
    if doubao_usr_dat is not None and doubao_usr_dat.exists():
        recs, d_stats = parse_doubao_usr_dat(doubao_usr_dat, splitter)
        doubao_tsv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_tsv = doubao_tsv_path.with_suffix(".tsv.tmp")
        with tmp_tsv.open("w", encoding="utf-8") as f:
            f.write("# Redacted-repo-ignored DoubaoIme personal export: word\\tpinyin\\tcount\\tptime\n")
            for w, py, cnt, pt in recs:
                f.write(f"{w}\t{py}\t{cnt}\t{pt}\n")
        os.replace(tmp_tsv, doubao_tsv_path)

        ul = UserLexicon(user_lex_path)
        merge_res = ul.bulk_merge(recs, autosave=True)
        doubao_report = {**d_stats, **merge_res, "user_lexicon_total": ul.stats()["total_entries"]}
        source_reports.append(doubao_report)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sources": source_reports,
        "system_lexicon": {
            "output_bin": str(out_bin.relative_to(ROOT)),
            "bin_bytes": out_bin.stat().st_size,
            "bin_sha256": hashlib.sha256(out_bin.read_bytes()).hexdigest(),
            "unique_pinyin_keys": len(exact_records),
            "unique_jianpin_keys": len(jianpin_records),
            "total_entries": total_entries,
            "previous_backup_path": previous_backup_path,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def rollback_lexicon(settings_path: Path) -> dict:
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    out_bin = ROOT / cfg["paths"]["lexicon_bin"]
    backups_dir = ROOT / cfg["paths"]["lexicon_backups_dir"]
    baks = sorted(backups_dir.glob("lexicon_*.bin"))
    if not baks:
        raise FileNotFoundError("No lexicon backups available to roll back")
    latest = baks[-1]
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    shutil.copy2(latest, tmp_bin)
    os.replace(tmp_bin, out_bin)
    return {
        "restored_from": str(latest.relative_to(ROOT)),
        "restored_sha256": hashlib.sha256(out_bin.read_bytes()).hexdigest(),
        "restored_bytes": out_bin.stat().st_size,
    }
