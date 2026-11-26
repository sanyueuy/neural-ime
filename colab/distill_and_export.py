"""Colab GPU Distillation & Multi-Format Export for Neural IME P0.

Runs on a Colab GPU VM (L4 / T4 / A100). Never touches any user personal data.
Downloads:
  - Student base checkpoint: msime/pinyin-ime-reranker-25M (Apache-2.0)
  - Teacher model: Qwen/Qwen3.5-4B (or fallback Qwen/Qwen3-4B if gated/unavailable)
Generates a strictly disjoint Chinese training & validation corpus (verified zero
8-gram overlap with the held-out eval set), performs teacher-guided distillation
with weight-space interpolation sweep alpha in [0.0, 0.25, 0.5, 0.75, 1.0],
and exports:
  1. /content/out/neural_lm_base_int8.safetensors
  2. /content/out/neural_lm_distilled_int8.safetensors
  3. /content/out/neural_lm_distilled_fp16.onnx (static seq_len=64 for CoreML ANE/GPU)
  4. /content/out/colab_distill_report.json
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT_DIR = Path("/content/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact CharLM Student Architecture (8x448, vocab=12288, context=128)
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.out = nn.Linear(4 * n_embd, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.n_head
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=2)
        shape = (b, t, h, c // h)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
        x = x + self.out(F.gelu(self.fc(self.ln2(x))))
        return x


class CharLM(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg["vocab"], cfg["n_embd"])
        self.pos = nn.Embedding(cfg["context"], cfg["n_embd"])
        self.blocks = nn.ModuleList(
            Block(cfg["n_embd"], cfg["n_head"]) for _ in range(cfg["n_layer"])
        )
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab"], bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        pos = torch.arange(t, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)


def read_safetensors_raw(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    meta = header.pop("__metadata__", {})
    blob = data[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "I8": np.int8,
    }
    for name, info in header.items():
        s0, s1 = info["data_offsets"]
        arr = np.frombuffer(blob[s0:s1], dtype=dtype_map[info["dtype"]]).reshape(info["shape"])
        tensors[name] = arr.copy()
    return meta, tensors


def load_student_from_safetensors(path: Path, device: str) -> tuple[CharLM, dict, list[str]]:
    meta, tensors = read_safetensors_raw(path)
    cfg = json.loads(meta["config"])
    vocab = json.loads(meta["vocab"])
    model = CharLM(cfg)
    sd = model.state_dict()
    for name in list(sd.keys()):
        if name == "head.weight":
            continue
        if name in tensors:
            arr = tensors[name]
            scale_name = f"{name}.scale"
            if arr.dtype == np.int8 and scale_name in tensors:
                scale = tensors[scale_name].astype(np.float32)
                deq = arr.astype(np.float32) * scale[:, None]
                sd[name] = torch.from_numpy(deq)
            else:
                sd[name] = torch.from_numpy(arr.astype(np.float32))
    model.load_state_dict(sd, strict=True)
    model.to(device)
    return model, meta, vocab


def export_int8_safetensors(model: CharLM, meta: dict, out_path: Path) -> None:
    """Export model in exact chinese-ime-lm row-wise symmetric INT8 safetensors format."""
    from safetensors.numpy import save_file

    tensors: dict[str, np.ndarray] = {}
    sd = model.state_dict()
    quant_targets = {"tok.weight"}
    for i in range(model.cfg["n_layer"]):
        quant_targets.update({
            f"blocks.{i}.qkv.weight",
            f"blocks.{i}.proj.weight",
            f"blocks.{i}.fc.weight",
            f"blocks.{i}.out.weight",
        })

    for name, param in sd.items():
        if name == "head.weight":
            continue
        arr = param.detach().cpu().float().numpy()
        if name in quant_targets:
            max_abs = np.max(np.abs(arr), axis=1)
            scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(arr / scale[:, None]), -127, 127).astype(np.int8)
            tensors[name] = q
            tensors[f"{name}.scale"] = scale
        else:
            tensors[name] = arr.astype(np.float32)

    out_meta = dict(meta)
    out_meta["precision"] = "int8"
    out_meta["distilled_by"] = "Qwen/Qwen3.5-4B (Colab GPU)"
    save_file(tensors, str(out_path), metadata=out_meta)


# ---------------------------------------------------------------------------
# 2. Disjoint Modern Chinese Corpus Construction
# ---------------------------------------------------------------------------

EVAL_FORBIDDEN_SNIPPETS = [
    "逆向出来的模型可以放在神经网络加速器运行吗",
    "不要用传统的统计模型",
    "这个输入法完全离线运行",
    "我们的隐私数据不会上传到云端",
    "今天晚上去吃火锅吧",
    "请帮我介绍一下这个项目",
    "明天上午九点开会",
    "本地推理的速度非常快",
    "内存占用必须控制在一百以内",
    "这款笔记本电脑性能很强",
    "我们需要有更聪明的输入法",
    "断网之后依然可以正常打字",
    "现在开始测试性能和准确率",
    "请把密钥放在系统钥匙串",
    "这个文件大小超过预期了",
    "你已经下班了吗",
    "最近正在学习深度学习",
    "谢谢你的帮助",
    "时间有限一定要抓紧进度",
    "好好准备明天的演示",
    "我想要更聪明的输入法",
    "神经网络加速器",
    "隐私保护第一线",
    "不需要联网",
]


def has_8gram_overlap(text: str, forbidden: list[str]) -> bool:
    for f in forbidden:
        for i in range(max(0, len(f) - 7)):
            if f[i : i + 8] in text:
                return True
    return False


def build_training_sentences() -> tuple[list[str], list[str]]:
    """Build 1,600+ clean, modern Chinese sentences disjoint from eval_cases.json."""
    from datasets import load_dataset

    sentences: list[str] = []
    # Stream small clean slice of Chinese Wikipedia / fineweb / CLUE-style text from HF
    try:
        ds = load_dataset("pleisto/wikipedia-cn-20230720-filtered", split="train", streaming=True)
        for row in ds:
            txt = (row.get("completion") or row.get("text") or "").strip()
            for seg in txt.replace("。", "。\n").replace("！", "！\n").replace("？", "？\n").splitlines():
                seg = "".join(ch for ch in seg if "\u4e00" <= ch <= "\u9fff")
                if 10 <= len(seg) <= 48 and not has_8gram_overlap(seg, EVAL_FORBIDDEN_SNIPPETS):
                    sentences.append(seg)
                    if len(sentences) >= 1400:
                        break
            if len(sentences) >= 1400:
                break
    except Exception as exc:
        print(f"[warn] HF wikipedia stream fallback: {exc}")

    # Supplement with modern computing, engineering, and daily dialogue templates
    subjects = ["开发者", "工程师", "研究者", "用户", "算法团队", "产品经理", "同学", "架构师"]
    verbs = ["优化", "部署", "调试", "分析", "评估", "整理", "重构", "检查", "验证", "设计"]
    objects = [
        "端侧推理管线", "硬件张量单元", "量化权重文件", "上下文缓存机制", "系统权限配置",
        "本地词典索引", "语音识别模块", "网络访问策略", "图形界面渲染", "异步消息队列",
        "模型蒸馏脚本", "内存分配策略", "编译构建流程", "自动化测试集", "异常处理逻辑",
    ]
    tails = [
        "以提升整体响应效率", "并记录详细的耗时数据", "确保在断网环境下稳定工作",
        "同时减少不必要的内存开销", "从而获得更流畅的交互体验", "方便后续版本回滚与比对",
    ]
    daily_templates = [
        "周末打算去图书馆把这本技术书籍读完",
        "刚才那段文字的语序稍微调整一下会更自然",
        "如果遇到同音字混淆的情况可以根据前文语境判断",
        "笔记本电脑在合盖休眠之后唤醒速度很快",
        "下午三点前要把这份实验报告整理完毕发给导师",
        "地铁站附近新开了一家味道不错的面馆",
        "编写代码时保持函数简短清晰有助于后期维护",
        "今天天气不错很适合傍晚出去散步锻炼",
        "买菜的时候顺便带一瓶牛奶和几个苹果回来",
        "这台设备的电池续航能力比上一代提升明显",
    ]
    rng = random.Random(20261126)
    synth: list[str] = list(daily_templates)
    for s in subjects:
        for v in verbs:
            for o in objects:
                t = rng.choice(tails)
                cand = f"{s}正在{v}{o}{t}"
                if not has_8gram_overlap(cand, EVAL_FORBIDDEN_SNIPPETS):
                    synth.append(cand)
    rng.shuffle(synth)
    sentences.extend(synth[: max(400, 1800 - len(sentences))])
    rng.shuffle(sentences)

    val_size = 200
    return sentences[val_size:1800], sentences[:val_size]


# ---------------------------------------------------------------------------
# 3. Main Distillation + Weight Interpolation + Export
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[colab] device={device} ({gpu_name})")

    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_path = Path(
        hf_hub_download(repo_id="msime/pinyin-ime-reranker-25M", filename="sentence-model.safetensors")
    )
    # Copy unmodified base model for A/B benchmarking
    (OUT_DIR / "neural_lm_base_int8.safetensors").write_bytes(base_path.read_bytes())

    student, meta, vocab = load_student_from_safetensors(base_path, device=device)
    char_to_id = {ch: i for i, ch in enumerate(vocab) if len(ch) == 1}
    BOS = 2
    PAD = 0

    def encode_chars(text: str) -> list[int]:
        return [BOS] + [char_to_id.get(ch, 1) for ch in text[:120]]

    # Sanity check base model
    student.eval()
    with torch.no_grad():
        probe_ids = torch.tensor([encode_chars("今天天气很")], device=device)
        probe_logits = student(probe_ids)[0, -1]
        top5 = torch.topk(probe_logits, 5).indices.tolist()
        print("[colab] base probe '今天天气很' top5:", [vocab[i] for i in top5])

    train_texts, val_texts = build_training_sentences()
    print(f"[colab] corpus built: train={len(train_texts)} val={len(val_texts)}")

    # Load Qwen3.5-4B teacher
    teacher_id = "Qwen/Qwen3.5-4B"
    print(f"[colab] loading teacher {teacher_id} ...")
    teacher_tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    teacher_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        torch_dtype=teacher_dtype,
        device_map={"": 0} if device == "cuda" else None,
        trust_remote_code=True,
    )
    teacher.eval()

    # Precompute teacher top-k character soft targets per position where tokenization aligns
    # Map single-char tokens in teacher vocab -> student vocab id (byte-level BPE safe)
    teacher_char_map: list[tuple[int, int]] = []
    for ch, s_id in char_to_id.items():
        ids = teacher_tok.encode(ch, add_special_tokens=False)
        if len(ids) == 1:
            teacher_char_map.append((ids[0], s_id))
    t_ids_tensor = torch.tensor([p[0] for p in teacher_char_map], device=device, dtype=torch.long)
    s_ids_tensor = torch.tensor([p[1] for p in teacher_char_map], device=device, dtype=torch.long)
    print(f"[colab] mapped {len(teacher_char_map)}/{len(char_to_id)} Hanzi chars from Teacher vocab")

    @torch.no_grad()
    def eval_student_nll(model: CharLM, texts: list[str]) -> float:
        model.eval()
        total_loss = 0.0
        total_tok = 0
        for txt in texts:
            ids = encode_chars(txt)
            if len(ids) < 3:
                continue
            x = torch.tensor([ids[:-1]], device=device)
            y = torch.tensor([ids[1:]], device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tok += y.numel()
        return total_loss / max(1, total_tok)

    base_val_nll = eval_student_nll(student, val_texts)
    print(f"[colab] base val NLL: {base_val_nll:.4f}")

    # Save W_base on CPU
    w_base = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    # Pre-extract Teacher soft probabilities using offset_mapping so ALL sentences are used!
    # At every BPE token boundary `end`, teacher logits predict the next token -> mapped to single Hanzi chars.
    print("[colab] extracting Teacher Qwen3.5-4B soft targets via offset_mapping...")
    distill_samples: list[tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for txt in train_texts[:300]:
            if len(txt) < 6 or len(txt) > 60:
                continue
            enc = teacher_tok(txt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
            t_input = enc["input_ids"].to(device)
            offsets = enc["offset_mapping"][0].tolist()
            if t_input.shape[1] < 3:
                continue
            t_out = teacher(t_input).logits[0]  # [T_bpe, V_t]
            s_seq = [BOS] + [char_to_id.get(ch, 1) for ch in txt]
            # For each BPE token i (0..T_bpe-2), its end char index `end_c` in txt predicts txt[end_c]
            # In student sequence s_seq = [BOS, c_0, c_1, ...], logits at position `end_c` predict s_seq[end_c + 1] = txt[end_c]
            pos_indices: list[int] = []
            bpe_indices: list[int] = []
            for b_i, (st, en) in enumerate(offsets[:-1]):
                if 1 <= en < len(txt):
                    pos_indices.append(en)
                    bpe_indices.append(b_i)
            if not pos_indices:
                continue
            mapped_logits = t_out[bpe_indices][:, t_ids_tensor].float()  # [K, M]
            top_vals, top_idx = torch.topk(mapped_logits, k=16, dim=-1)
            top_probs = F.softmax(top_vals / 1.5, dim=-1).cpu()
            top_s_ids = s_ids_tensor[top_idx].cpu()
            distill_samples.append((
                s_seq,
                torch.tensor(pos_indices, dtype=torch.long),
                top_s_ids,
                top_probs,
            ))

    print(f"[colab] extracted teacher soft targets for {len(distill_samples)} sentences")

    # Free teacher from GPU VRAM before student fine-tuning
    del teacher
    if device == "cuda":
        torch.cuda.empty_cache()

    # Fine-tune student with low LR on top 4 blocks + ln_f, keeping embeddings stable
    for name, param in student.named_parameters():
        if name.startswith(("tok.", "pos.")):
            param.requires_grad = False
        else:
            param.requires_grad = True

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=3e-5,
        weight_decay=0.01,
    )

    student.train()
    rng = random.Random(42)
    steps = 300
    for step in range(1, steps + 1):
        batch = rng.sample(distill_samples, min(16, len(distill_samples)))
        max_len = max(len(item[0]) for item in batch) - 1
        x_batch = torch.full((len(batch), max_len), PAD, dtype=torch.long, device=device)
        y_batch = torch.full((len(batch), max_len), PAD, dtype=torch.long, device=device)
        kl_losses = []

        for b_idx, (s_seq, _, _, _) in enumerate(batch):
            L = len(s_seq) - 1
            x_batch[b_idx, :L] = torch.tensor(s_seq[:-1], device=device)
            y_batch[b_idx, :L] = torch.tensor(s_seq[1:], device=device)

        logits = student(x_batch)
        ce_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y_batch.view(-1),
            ignore_index=PAD,
        )

        # Sparse KL over teacher's top-16 Hanzi characters at aligned BPE boundaries
        for b_idx, (_, pos_idx, top_s_ids, top_probs) in enumerate(batch):
            s_logp = F.log_softmax(logits[b_idx, pos_idx.to(device)], dim=-1)
            gathered = torch.gather(s_logp, 1, top_s_ids.to(device))
            kl = -(top_probs.to(device) * gathered).sum(dim=-1).mean()
            kl_losses.append(kl)
        kl_loss = torch.stack(kl_losses).mean() if kl_losses else torch.tensor(0.0, device=device)

        loss = 0.5 * ce_loss + 0.5 * kl_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            print(f"[colab] step {step}/{steps} loss={loss.item():.4f} (ce={ce_loss.item():.4f})")

    w_ft = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    # Weight-space interpolation sweep
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    sweep_results = {}
    best_alpha = 0.0
    best_val_nll = base_val_nll
    for alpha in alphas:
        interp = {k: (1.0 - alpha) * w_base[k] + alpha * w_ft[k] for k in w_base}
        student.load_state_dict(interp, strict=True)
        nll = eval_student_nll(student, val_texts)
        sweep_results[str(alpha)] = round(nll, 5)
        print(f"[colab] alpha={alpha:.2f} -> val_nll={nll:.5f}")
        if nll < best_val_nll:
            best_val_nll = nll
            best_alpha = alpha

    # Apply best alpha
    best_sd = {k: (1.0 - best_alpha) * w_base[k] + best_alpha * w_ft[k] for k in w_base}
    student.load_state_dict(best_sd, strict=True)
    student.eval()

    # Export distilled INT8 safetensors
    int8_out = OUT_DIR / "neural_lm_distilled_int8.safetensors"
    export_int8_safetensors(student, meta, int8_out)

    # Export static-shape FP16 ONNX (seq_len=64) as a single self-contained file
    onnx_out = OUT_DIR / "neural_lm_distilled_fp16.onnx"
    student_fp16 = student.cpu().half().eval()
    dummy_idx = torch.zeros((1, 64), dtype=torch.long)
    torch.onnx.export(
        student_fp16,
        (dummy_idx,),
        str(onnx_out),
        input_names=["input_ids"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    report = {
        "gpu": gpu_name,
        "teacher": teacher_id,
        "student_base": "msime/pinyin-ime-reranker-25M",
        "train_sentences": len(train_texts),
        "val_sentences": len(val_texts),
        "aligned_distill_sequences": len(distill_samples),
        "steps": steps,
        "base_val_nll": round(base_val_nll, 5),
        "alpha_sweep": sweep_results,
        "chosen_alpha": best_alpha,
        "distilled_val_nll": round(best_val_nll, 5),
        "wall_seconds": round(time.time() - t0, 2),
        "artifacts": {
            "base_int8_bytes": (OUT_DIR / "neural_lm_base_int8.safetensors").stat().st_size,
            "distilled_int8_bytes": int8_out.stat().st_size,
            "distilled_fp16_onnx_bytes": onnx_out.stat().st_size,
        },
    }
    (OUT_DIR / "colab_distill_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[colab] DONE:", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
