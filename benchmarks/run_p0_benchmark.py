"""M5 Real-Machine Benchmark & Accuracy/Latency/Memory Evaluator for P0.

Measures:
1. Live process physical memory footprint via macOS `/usr/bin/footprint`
2. Latency (p50, p95, mean ms) across:
   - M5 GPU Neural Accelerators (MLX)
   - M5 ANE/CoreML (ONNXRuntime CoreMLExecutionProvider)
   - M5 Pure CPU (ONNXRuntime CPUExecutionProvider)
3. Top-1, Top-3, and Character Error Rate (CER) on `benchmarks/eval_cases.json`:
   - Lexicon-only baseline (zero neural scoring)
   - Base 25M Transformer (msime/pinyin-ime-reranker-25M)
   - Colab Qwen3.5-4B Distilled 25M Transformer
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from engine.decoder import NeuralPinyinDecoder  # noqa: E402
from engine.neural_lm import MLXCharLM, ONNXBenchmarkScorer  # noqa: E402
from engine.pinyin import PinyinSplitter  # noqa: E402
from engine.trie import ConstraintTrie  # noqa: E402


def levenshtein_chars(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def lexicon_only_decode(trie: ConstraintTrie, splitter: PinyinSplitter, raw_pinyin: str) -> str:
    """Zero-neural baseline: shortest-path DP using only ConstraintTrie (first entry)."""
    cleaned, edges = splitter.build_lattice(raw_pinyin)
    n = len(cleaned)
    if n == 0:
        return ""
    dp: list[tuple[int, str] | None] = [None] * (n + 1)
    dp[0] = (0, "")
    for i in range(n):
        if dp[i] is None:
            continue
        seg_cnt, text = dp[i]
        # Try multi-syllable exact matches up to 4 syllables
        stack = [(i, ())]
        while stack:
            pos, syls = stack.pop()
            if syls:
                words = trie.lookup_exact(syls)
                if words:
                    cand = (seg_cnt + 1, text + words[0])
                    if dp[pos] is None or cand[0] < dp[pos][0]:
                        dp[pos] = cand
            if len(syls) >= 4 or pos >= n:
                continue
            for e in edges[pos]:
                if not e.is_jianpin:
                    nxt = syls + (e.token,)
                    if trie.has_prefix(nxt):
                        stack.append((e.end, nxt))
    return dp[n][1] if dp[n] is not None else ""


def evaluate_model(
    name: str,
    model_path: Path,
    trie: ConstraintTrie,
    cases: list[dict],
) -> dict:
    lm = MLXCharLM(model_path)
    decoder = NeuralPinyinDecoder(lm=lm, trie=trie, beam_size=5)

    # Warmup M5 GPU kernels
    _ = decoder.decode("nihao", left_context="今天", top_k=3)

    latencies_ms: list[float] = []
    by_cat: dict[str, dict] = {}
    top1_hits = 0
    top3_hits = 0
    total_chars = 0
    total_edits = 0
    sample_outputs: list[dict] = []

    for c in cases:
        cat = c["category"]
        if cat not in by_cat:
            by_cat[cat] = {"count": 0, "top1": 0, "top3": 0, "edits": 0, "chars": 0, "lat_ms": []}

        t0 = time.perf_counter()
        res = decoder.decode(c["pinyin"], left_context=c.get("context", ""), top_k=3)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        preds = [cand.text for cand in res.candidates]
        pred1 = preds[0] if preds else ""
        target = c["target"]
        edits = levenshtein_chars(pred1, target)

        hit1 = int(pred1 == target)
        hit3 = int(target in preds[:3])
        top1_hits += hit1
        top3_hits += hit3
        total_chars += len(target)
        total_edits += edits

        bc = by_cat[cat]
        bc["count"] += 1
        bc["top1"] += hit1
        bc["top3"] += hit3
        bc["edits"] += edits
        bc["chars"] += len(target)
        bc["lat_ms"].append(dt_ms)

        if len(sample_outputs) < 10 or not hit1:
            sample_outputs.append({
                "id": c["id"],
                "pinyin": c["pinyin"],
                "context": c.get("context", ""),
                "target": target,
                "pred1": pred1,
                "top3": preds,
                "lat_ms": round(dt_ms, 2),
                "hit1": bool(hit1),
            })

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)]

    cat_summary = {}
    for cat, bc in by_cat.items():
        lats = sorted(bc["lat_ms"])
        cat_summary[cat] = {
            "count": bc["count"],
            "top1_acc": round(bc["top1"] / bc["count"] * 100, 2),
            "top3_acc": round(bc["top3"] / bc["count"] * 100, 2),
            "cer_pct": round(bc["edits"] / max(1, bc["chars"]) * 100, 2),
            "p50_ms": round(lats[len(lats) // 2], 2),
            "mean_ms": round(sum(lats) / len(lats), 2),
        }

    return {
        "model": name,
        "top1_acc": round(top1_hits / len(cases) * 100, 2),
        "top3_acc": round(top3_hits / len(cases) * 100, 2),
        "cer_pct": round(total_edits / max(1, total_chars) * 100, 2),
        "latency_ms": {
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 2),
        },
        "by_category": cat_summary,
        "samples": sample_outputs[:15],
    }


def benchmark_backends(distilled_safetensors: Path, distilled_onnx: Path) -> dict:
    """Compare single-forward-pass latency on M5: MLX GPU vs ONNX CoreML vs ONNX CPU."""
    lm = MLXCharLM(distilled_safetensors)
    sample_ids = lm.encode_text("逆向出来的模型可以放在神经网络加速器运行吗", prepend_bos=True)

    # 1. MLX M5 GPU Neural Accelerators (full seq + 1-step KV cached)
    import mlx.core as mx

    arr = mx.array([sample_ids], dtype=mx.int32)
    for _ in range(5):
        logits, kv = lm.forward_logits_and_cache(arr)
        mx.eval(logits)

    mlx_full_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        logits, kv = lm.forward_logits_and_cache(arr)
        mx.eval(logits)
        mlx_full_ms.append((time.perf_counter() - t0) * 1000.0)

    _, base_kv = lm.encode_prefix("逆向出来的模型可以放在神经网络")
    mlx_step_ms = []
    for _ in range(5):
        lp, _ = lm.forward_logits_and_cache(mx.array([[100]], dtype=mx.int32), cache=base_kv)
        mx.eval(lp)
    for _ in range(50):
        t0 = time.perf_counter()
        lp, _ = lm.forward_logits_and_cache(mx.array([[100]], dtype=mx.int32), cache=base_kv)
        mx.eval(lp)
        mlx_step_ms.append((time.perf_counter() - t0) * 1000.0)

    results = {
        "mlx_m5_gpu_full_seq_ms": round(sum(mlx_full_ms) / len(mlx_full_ms), 3),
        "mlx_m5_gpu_kv_step_ms": round(sum(mlx_step_ms) / len(mlx_step_ms), 3),
    }

    if distilled_onnx.exists():
        for label, use_cm in (("onnx_coreml_seq64_ms", True), ("onnx_cpu_seq64_ms", False)):
            scorer = ONNXBenchmarkScorer(distilled_onnx, use_coreml=use_cm)
            for _ in range(5):
                _ = scorer.forward_seq64(sample_ids)
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                _ = scorer.forward_seq64(sample_ids)
                times.append((time.perf_counter() - t0) * 1000.0)
            results[label] = round(sum(times) / len(times), 3)
            results[f"{label}_providers"] = scorer.active_providers

    return results


def measure_footprint_mb(model_path: Path, lexicon_path: Path) -> dict:
    """Spawn a clean worker process holding mmap Trie + MLXCharLM and run macOS footprint."""
    worker_code = (
        "import sys, time, mlx.core as mx; "
        f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "from engine.trie import ConstraintTrie; "
        "from engine.neural_lm import MLXCharLM; "
        "from engine.decoder import NeuralPinyinDecoder; "
        f"trie = ConstraintTrie.from_mmap({str(lexicon_path)!r}); "
        f"lm = MLXCharLM({str(model_path)!r}); "
        "dec = NeuralPinyinDecoder(lm, trie); "
        "_ = dec.decode('nihao', left_context='今天'); "
        "mx.clear_cache(); "
        "print('READY', flush=True); "
        "time.sleep(15)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"Worker failed: {proc.stderr.read()}")
        fp = subprocess.run(
            ["/usr/bin/footprint", str(proc.pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        m = re.search(r"phys_footprint:\s*([\d.]+)\s*(MB|KB|GB)", fp.stdout)
        val_mb = None
        if m:
            num = float(m.group(1))
            unit = m.group(2)
            val_mb = num / 1024.0 if unit == "KB" else (num * 1024.0 if unit == "GB" else num)
        return {
            "pid": proc.pid,
            "phys_footprint_mb": round(val_mb, 2) if val_mb is not None else None,
            "raw_excerpt": "\n".join(
                ln for ln in fp.stdout.splitlines() if "phys_footprint" in ln or "Total" in ln
            )[:500],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-check", action="store_true")
    args = parser.parse_args()

    lexicon_path = ROOT / "data" / "lexicon" / "lexicon.bin"
    eval_path = ROOT / "benchmarks" / "eval_cases.json"
    base_model = ROOT / "models" / "neural_lm_base_mlx_q8.safetensors"
    distilled_model = ROOT / "models" / "neural_lm_distilled_mlx_q8.safetensors"
    distilled_onnx = ROOT / "models" / "neural_lm_distilled_fp16.onnx"

    cases = json.loads(eval_path.read_text(encoding="utf-8"))["cases"]
    trie = ConstraintTrie.from_mmap(lexicon_path)
    splitter = PinyinSplitter(fuzzy=False, allow_jianpin=True)

    if args.offline_check:
        # Fast offline verification mode inside sandbox-exec (deny network*)
        lm = MLXCharLM(distilled_model)
        dec = NeuralPinyinDecoder(lm, trie)
        res = dec.decode("nixiangchulaidemoxingkeyifangzaishenjingwangluojiasuqiyunxingma")
        print("OFFLINE_CHECK_OK:", res.candidates[0].text if res.candidates else "EMPTY")
        return

    # 1. Lexicon-only zero-neural baseline
    lex_hits = 0
    lex_edits = 0
    lex_chars = 0
    for c in cases:
        pred = lexicon_only_decode(trie, splitter, c["pinyin"])
        lex_hits += int(pred == c["target"])
        lex_edits += levenshtein_chars(pred, c["target"])
        lex_chars += len(c["target"])
    lex_baseline = {
        "model": "lexicon_only_no_neural",
        "top1_acc": round(lex_hits / len(cases) * 100, 2),
        "cer_pct": round(lex_edits / max(1, lex_chars) * 100, 2),
    }

    # 2. Evaluate Base vs Distilled Neural LM
    base_res = evaluate_model("msime_base_25M_mlx_m5", base_model, trie, cases)
    dist_res = evaluate_model("qwen3.5_distilled_25M_mlx_m5", distilled_model, trie, cases)

    # 3. Hardware backend latency comparison (MLX M5 GPU vs CoreML vs CPU)
    backend_lat = benchmark_backends(distilled_model, distilled_onnx)

    # 4. Real live process memory footprint
    footprint_res = measure_footprint_mb(distilled_model, lexicon_path)

    report = {
        "lexicon_baseline": lex_baseline,
        "base_neural": base_res,
        "distilled_neural": dist_res,
        "backend_microbenchmark": backend_lat,
        "memory_footprint": footprint_res,
        "doubao_reference_footprint_mb": 148.0,
    }
    out_path = ROOT / "benchmarks" / "p0_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
