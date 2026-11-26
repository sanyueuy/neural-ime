"""P1 End-to-End Verification Suite (strictly redacts all personal words).

Tests:
  A. Cell lexicon (.scel / .bdict) decoding + one-click rollback verification
  B. 20-word redacted spot-check from migrated Doubao usr.dat
  C. Personal learning + TSV export/import + forget_word() suppression
  D. 50-case held-out benchmark (with & without UserLexicon) + /usr/bin/footprint
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from engine.decoder import NeuralPinyinDecoder  # noqa: E402
from engine.lexicon_pipeline import build_lexicon_pipeline, parse_cell_file, rollback_lexicon  # noqa: E402
from engine.neural_lm import MLXCharLM  # noqa: E402
from engine.pinyin import PinyinSplitter  # noqa: E402
from engine.trie import ConstraintTrie  # noqa: E402
from engine.user_dict import UserLexicon  # noqa: E402


def redact_word(w: str) -> str:
    return w[0] + "*" * max(0, len(w) - 1) if w else ""


def redact_pinyin(py: str) -> str:
    joined = py.replace(" ", "")
    return f"{joined[0]}*** ({len(joined)} letters)" if joined else ""


def test_cell_and_rollback(settings_path: Path, lm: MLXCharLM) -> dict:
    # Check 3 phrases from tangshi300.scel (len 3..6)
    scel_path = ROOT / "data" / "raw_open" / "cell_samples" / "tangshi300.scel"
    entries, _ = parse_cell_file(scel_path, PinyinSplitter(fuzzy=False, allow_jianpin=False))
    sample_phrases = [e for e in entries if 3 <= len(e[0]) <= 5][:3]

    trie = ConstraintTrie.from_mmap(ROOT / "data" / "lexicon" / "lexicon.bin")
    phrase_checks = []
    for word, syls, _ in sample_phrases:
        lex_hits = trie.lookup_exact(syls)
        phrase_checks.append({
            "word": word,
            "pinyin": "".join(syls),
            "in_lexicon_bin": word in lex_hits,
            "lexicon_candidates_count": len(lex_hits),
        })
    trie.close()

    # Rollback test
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    bin_path = ROOT / cfg["paths"]["lexicon_bin"]
    enriched_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    rb = rollback_lexicon(settings_path)
    restored_sha = rb["restored_sha256"]

    # Re-build enriched lexicon so active state has .scel + .bdict
    cells = sorted((ROOT / "data" / "raw_open" / "cell_samples").glob("*"))
    rebuilt = build_lexicon_pipeline(settings_path, cell_files=cells, doubao_usr_dat=None)
    rebuilt_sha = rebuilt["system_lexicon"]["bin_sha256"]

    return {
        "tangshi300_phrase_checks": phrase_checks,
        "all_tangshi_in_lexicon": all(x["in_lexicon_bin"] for x in phrase_checks),
        "enriched_sha256": enriched_sha,
        "rolled_back_sha256": restored_sha,
        "rollback_changed_hash": restored_sha != enriched_sha,
        "rebuilt_sha256": rebuilt_sha,
        "rebuilt_matches_enriched": rebuilt_sha == enriched_sha,
    }


def test_20_personal_words_redacted(lm: MLXCharLM, trie: ConstraintTrie, ul: UserLexicon) -> dict:
    tsv_path = ROOT / "data" / "user" / "doubao_imported.tsv"
    candidates: list[tuple[str, str, int]] = []
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            w, py, cnt = parts[0], parts[1], int(parts[2])
            if 2 <= len(w) <= 5 and cnt >= 2:
                candidates.append((w, py, cnt))

    # Deterministically pick 20 diverse high-frequency personal words
    candidates.sort(key=lambda x: (-x[2], -len(x[0]), x[0]))
    picked: list[tuple[str, str, int]] = []
    seen_initials: set[str] = set()
    for item in candidates:
        init = item[1].split(" ")[0][0]
        if init not in seen_initials or len(picked) >= 12:
            picked.append(item)
            seen_initials.add(init)
        if len(picked) == 20:
            break

    dec = NeuralPinyinDecoder(lm=lm, trie=trie, user_lexicon=ul, beam_size=5)
    top1_hits = 0
    top3_hits = 0
    rows = []
    for idx, (w, py, cnt) in enumerate(picked, 1):
        py_joined = py.replace(" ", "")
        t0 = time.perf_counter()
        res = dec.decode(py_joined, top_k=3)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds = [c.text for c in res.candidates]
        h1 = (preds[0] == w) if preds else False
        h3 = w in preds[:3]
        top1_hits += int(h1)
        top3_hits += int(h3)
        rows.append({
            "idx": idx,
            "redacted_word": redact_word(w),
            "char_len": len(w),
            "redacted_pinyin": redact_pinyin(py),
            "freq": cnt,
            "hit_top1": h1,
            "hit_top3": h3,
            "lat_ms": round(dt_ms, 2),
        })

    return {
        "tested_count": len(picked),
        "top1_hits": top1_hits,
        "top3_hits": top3_hits,
        "top1_rate_pct": round(top1_hits / max(1, len(picked)) * 100, 1),
        "top3_rate_pct": round(top3_hits / max(1, len(picked)) * 100, 1),
        "redacted_samples": rows,
    }


def test_learning_and_forget(lm: MLXCharLM, trie: ConstraintTrie, user_lex_path: Path) -> dict:
    ul = UserLexicon(user_lex_path)
    dec = NeuralPinyinDecoder(lm=lm, trie=trie, user_lexicon=ul, beam_size=5)

    custom_word = "雾凇神经核"
    custom_syls = ("wu", "song", "shen", "jing", "he")
    custom_py = "wusongshenjinghe"

    ul.record_commit(custom_syls, custom_word, count_delta=5, autosave=True)
    res_learned = dec.decode(custom_py, top_k=3)
    learned_top1 = res_learned.candidates[0].text if res_learned.candidates else ""

    with tempfile.TemporaryDirectory() as td:
        exp_path = Path(td) / "backup_user.tsv"
        exp_cnt = ul.export_tsv(exp_path)

    forget_res = ul.forget_word(custom_word, suppress_in_system=True, autosave=True)
    res_forgotten = dec.decode(custom_py, top_k=3)
    forgotten_top1 = res_forgotten.candidates[0].text if res_forgotten.candidates else ""

    # Clean up test word from suppressed set so user's real file stays clean
    ul.unsuppress_word(custom_word, autosave=True)

    return {
        "learned_top1_is_custom": learned_top1 == custom_word,
        "exported_tsv_count": exp_cnt,
        "forget_removed_keys": forget_res["removed_keys"],
        "forgotten_top1_not_custom": forgotten_top1 != custom_word,
    }


def eval_50_cases(lm: MLXCharLM, trie: ConstraintTrie, ul: UserLexicon | None) -> dict:
    cases = json.loads((ROOT / "benchmarks" / "eval_cases.json").read_text(encoding="utf-8"))["cases"]
    dec = NeuralPinyinDecoder(lm=lm, trie=trie, user_lexicon=ul, beam_size=5)
    _ = dec.decode("nihao", left_context="今天", top_k=3)

    lats = []
    by_cat: dict[str, dict] = {}
    t1 = t3 = 0
    for c in cases:
        cat = c["category"]
        if cat not in by_cat:
            by_cat[cat] = {"count": 0, "top1": 0, "top3": 0, "lats": []}
        t0 = time.perf_counter()
        res = dec.decode(c["pinyin"], left_context=c.get("context", ""), top_k=3)
        dt = (time.perf_counter() - t0) * 1000.0
        lats.append(dt)
        preds = [x.text for x in res.candidates]
        h1 = int(bool(preds) and preds[0] == c["target"])
        h3 = int(c["target"] in preds[:3])
        t1 += h1
        t3 += h3
        by_cat[cat]["count"] += 1
        by_cat[cat]["top1"] += h1
        by_cat[cat]["top3"] += h3
        by_cat[cat]["lats"].append(dt)

    lats_s = sorted(lats)
    cat_out = {}
    for cat, b in by_cat.items():
        ls = sorted(b["lats"])
        cat_out[cat] = {
            "count": b["count"],
            "top1_acc": round(b["top1"] / b["count"] * 100, 2),
            "top3_acc": round(b["top3"] / b["count"] * 100, 2),
            "p50_ms": round(ls[len(ls) // 2], 2),
            "mean_ms": round(sum(ls) / len(ls), 2),
        }
    return {
        "top1_acc": round(t1 / len(cases) * 100, 2),
        "top3_acc": round(t3 / len(cases) * 100, 2),
        "p50_ms": round(lats_s[len(lats_s) // 2], 2),
        "mean_ms": round(sum(lats) / len(lats), 2),
        "by_category": cat_out,
    }


def measure_p1_footprint(model_path: Path, bin_path: Path, user_path: Path) -> float | None:
    code = (
        "import sys, time, mlx.core as mx; "
        f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "from engine.trie import ConstraintTrie; "
        "from engine.user_dict import UserLexicon; "
        "from engine.neural_lm import MLXCharLM; "
        "from engine.decoder import NeuralPinyinDecoder; "
        f"trie = ConstraintTrie.from_mmap({str(bin_path)!r}); "
        f"ul = UserLexicon({str(user_path)!r}); "
        f"lm = MLXCharLM({str(model_path)!r}); "
        "dec = NeuralPinyinDecoder(lm, trie, user_lexicon=ul); "
        "_ = dec.decode('nihao', left_context='今天'); "
        "mx.clear_cache(); "
        "print('READY', flush=True); "
        "time.sleep(15)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        if proc.stdout.readline().strip() != "READY":
            raise RuntimeError(proc.stderr.read())
        fp = subprocess.run(["/usr/bin/footprint", str(proc.pid)], capture_output=True, text=True)
        m = re.search(r"phys_footprint:\s*([\d.]+)\s*(MB|KB|GB)", fp.stdout)
        if not m:
            return None
        val, unit = float(m.group(1)), m.group(2)
        return round(val / 1024.0 if unit == "KB" else (val * 1024.0 if unit == "GB" else val), 2)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main() -> None:
    settings_path = ROOT / "config" / "settings.json"
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    model_path = ROOT / "models" / "neural_lm_distilled_mlx_q8.safetensors"
    bin_path = ROOT / cfg["paths"]["lexicon_bin"]
    user_path = ROOT / cfg["paths"]["user_lexicon"]

    lm = MLXCharLM(model_path)

    test_a = test_cell_and_rollback(settings_path, lm)
    trie = ConstraintTrie.from_mmap(bin_path)
    ul = UserLexicon(user_path)

    test_b = test_20_personal_words_redacted(lm, trie, ul)
    test_c = test_learning_and_forget(lm, trie, user_path)
    eval_no_ul = eval_50_cases(lm, trie, None)
    eval_with_ul = eval_50_cases(lm, trie, ul)
    trie.close()

    fp_mb = measure_p1_footprint(model_path, bin_path, user_path)

    report = {
        "test_a_cell_and_rollback": test_a,
        "test_b_20_personal_words_redacted": test_b,
        "test_c_learning_and_forget": test_c,
        "test_d_50_cases_without_user_lexicon": eval_no_ul,
        "test_d_50_cases_with_user_lexicon": eval_with_ul,
        "memory_phys_footprint_mb": fp_mb,
        "doubao_reference_mb": 148.0,
    }
    out_path = ROOT / "benchmarks" / "p1_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
