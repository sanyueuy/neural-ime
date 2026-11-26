"""Native Apple Silicon M5 neural language model runtimes.

Supports:
1. MLXCharLM (M5 GPU Neural Accelerators via Metal 4 Tensor API):
   - Zero-copy `mx.load()` of native 8-bit MLX quantized safetensors (~27 MB)
   - Uses `mx.quantized_matmul` for linear layers & tied output head
   - Uses incremental KV Cache (`encode_prefix` + `forward_logits_and_cache`)
2. ONNXBenchmarkScorer:
   - CoreMLExecutionProvider (M5 ANE / GPU) vs CPUExecutionProvider
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

PAD, UNK, BOS = 0, 1, 2
Q_GROUP = 64
Q_BITS = 8


@dataclass
class KVCache:
    """Per-layer KV cache: each entry is (K, V) with shape [B, H, T, D]."""

    layers: list[tuple[mx.array, mx.array]]

    @property
    def seq_len(self) -> int:
        return int(self.layers[0][0].shape[2]) if self.layers else 0

    def repeat(self, batch_size: int) -> KVCache:
        if batch_size == 1:
            return self
        return KVCache(
            layers=[
                (
                    mx.broadcast_to(k, (batch_size, *k.shape[1:])),
                    mx.broadcast_to(v, (batch_size, *v.shape[1:])),
                )
                for k, v in self.layers
            ]
        )

    @classmethod
    def stack(cls, caches: list[KVCache]) -> KVCache:
        """Stack B caches with identical seq_len into a single batched KVCache."""
        if len(caches) == 1:
            return caches[0]
        n_layers = len(caches[0].layers)
        stacked = []
        for idx in range(n_layers):
            ks = mx.concatenate([c.layers[idx][0] for c in caches], axis=0)
            vs = mx.concatenate([c.layers[idx][1] for c in caches], axis=0)
            stacked.append((ks, vs))
        return cls(layers=stacked)


class MLXQuantBlock:
    def __init__(self, n_embd: int, n_head: int, prefix: str, w: dict[str, mx.array]) -> None:
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1_w = w[f"{prefix}ln1.weight"]
        self.ln1_b = w[f"{prefix}ln1.bias"]
        self.qkv_q = (w[f"{prefix}qkv.weight.weight"], w[f"{prefix}qkv.weight.scales"], w[f"{prefix}qkv.weight.biases"])
        self.qkv_b = w[f"{prefix}qkv.bias"]
        self.proj_q = (w[f"{prefix}proj.weight.weight"], w[f"{prefix}proj.weight.scales"], w[f"{prefix}proj.weight.biases"])
        self.proj_b = w[f"{prefix}proj.bias"]

        self.ln2_w = w[f"{prefix}ln2.weight"]
        self.ln2_b = w[f"{prefix}ln2.bias"]
        self.fc_q = (w[f"{prefix}fc.weight.weight"], w[f"{prefix}fc.weight.scales"], w[f"{prefix}fc.weight.biases"])
        self.fc_b = w[f"{prefix}fc.bias"]
        self.out_q = (w[f"{prefix}out.weight.weight"], w[f"{prefix}out.weight.scales"], w[f"{prefix}out.weight.biases"])
        self.out_b = w[f"{prefix}out.bias"]

    @staticmethod
    def _qlinear(x: mx.array, q: tuple[mx.array, mx.array, mx.array], bias: mx.array) -> mx.array:
        return mx.quantized_matmul(x, q[0], q[1], q[2], transpose=True, group_size=Q_GROUP, bits=Q_BITS) + bias

    def forward_with_cache(
        self,
        x: mx.array,
        cache: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        b, t, c = x.shape
        normed = mx.fast.layer_norm(x, self.ln1_w, self.ln1_b, eps=1e-5)
        qkv = self._qlinear(normed, self.qkv_q, self.qkv_b)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = q.reshape(b, t, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)

        mask = "causal" if t > 1 else None
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(b, t, c)
        x = x + self._qlinear(y, self.proj_q, self.proj_b)

        m = mx.fast.layer_norm(x, self.ln2_w, self.ln2_b, eps=1e-5)
        m = nn.gelu(self._qlinear(m, self.fc_q, self.fc_b))
        m = self._qlinear(m, self.out_q, self.out_b)
        return x + m, (k, v)


class MLXCharLM:
    """M5 GPU Neural Accelerator-backed 8-bit Quantized Character Transformer LM."""

    def __init__(self, model_path: str | Path, vocab_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path)
        vp = Path(vocab_path) if vocab_path else self.model_path.parent / "vocab.json"
        self.vocab: list[str] = json.loads(vp.read_text(encoding="utf-8"))
        self.char_to_id: dict[str, int] = {
            ch: idx for idx, ch in enumerate(self.vocab) if len(ch) == 1
        }

        weights, metadata = mx.load(str(self.model_path), return_metadata=True)
        self.cfg = json.loads(metadata["config"])
        self.context_len: int = int(self.cfg["context"])

        self.tok_w = weights["tok.weight.weight"]
        self.tok_scales = weights["tok.weight.scales"]
        self.tok_biases = weights["tok.weight.biases"]
        self.pos_weight = weights["pos.weight"]
        self.ln_f_w = weights["ln_f.weight"]
        self.ln_f_b = weights["ln_f.bias"]

        self.blocks: list[MLXQuantBlock] = [
            MLXQuantBlock(int(self.cfg["n_embd"]), int(self.cfg["n_head"]), f"blocks.{i}.", weights)
            for i in range(int(self.cfg["n_layer"]))
        ]
        mx.eval(self.tok_w, self.tok_scales, self.tok_biases, self.pos_weight, self.ln_f_w, self.ln_f_b)

    def _embed_tokens(self, token_ids: mx.array) -> mx.array:
        return mx.dequantize(
            self.tok_w[token_ids],
            self.tok_scales[token_ids],
            self.tok_biases[token_ids],
            group_size=Q_GROUP,
            bits=Q_BITS,
        )

    def encode_text(self, text: str, prepend_bos: bool = True) -> list[int]:
        ids = [self.char_to_id.get(ch, UNK) for ch in text]
        if prepend_bos:
            ids = [BOS] + ids
        if len(ids) >= self.context_len:
            ids = [BOS] + ids[-(self.context_len - 1) :]
        return ids

    def forward_logits_and_cache(
        self,
        token_ids: mx.array,
        cache: KVCache | None = None,
    ) -> tuple[mx.array, KVCache]:
        b, t = token_ids.shape
        offset = cache.seq_len if cache is not None else 0
        if offset + t > self.context_len:
            offset = max(0, self.context_len - t)
            cache = None

        pos_ids = mx.arange(offset, offset + t, dtype=mx.int32)
        x = self._embed_tokens(token_ids) + self.pos_weight[pos_ids][None, :, :]
        new_layers: list[tuple[mx.array, mx.array]] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = cache.layers[idx] if cache is not None else None
            x, kv = block.forward_with_cache(x, layer_cache)
            new_layers.append(kv)
        x = mx.fast.layer_norm(x, self.ln_f_w, self.ln_f_b, eps=1e-5)
        logits = mx.quantized_matmul(
            x, self.tok_w, self.tok_scales, self.tok_biases, transpose=True, group_size=Q_GROUP, bits=Q_BITS
        )
        return logits, KVCache(layers=new_layers)

    def encode_prefix(self, left_context: str) -> tuple[np.ndarray, KVCache]:
        ids = self.encode_text(left_context, prepend_bos=True)
        arr = mx.array([ids], dtype=mx.int32)
        logits, kv = self.forward_logits_and_cache(arr, cache=None)
        last_logp = nn.log_softmax(logits[0, -1].astype(mx.float32), axis=-1)
        mx.eval(last_logp, *[t for pair in kv.layers for t in pair])
        return np.array(last_logp, dtype=np.float32), kv


class ONNXBenchmarkScorer:
    """ONNX Runtime wrapper for M5 CoreML (ANE/GPU) vs CPU latency comparison."""

    def __init__(self, onnx_path: str | Path, use_coreml: bool = True) -> None:
        import onnxruntime as ort

        providers: list = (
            [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CPUExecutionProvider"]
            if use_coreml
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.active_providers = self.session.get_providers()

    def forward_seq64(self, ids: list[int]) -> np.ndarray:
        buf = np.zeros((1, 64), dtype=np.int64)
        n = min(len(ids), 64)
        buf[0, :n] = ids[:n]
        out = self.session.run(None, {"input_ids": buf})[0]
        return out[0, max(0, n - 1)]
