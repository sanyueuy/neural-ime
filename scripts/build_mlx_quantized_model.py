"""Convert Colab safetensors weights into native MLX 8-bit quantized models.

Uses nn.QuantizedLinear / nn.QuantizedEmbedding (group_size=64, bits=8) so
`mx.load()` maps weights directly into M5 unified memory with ~27 MB footprint.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def read_safetensors_raw(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    meta = header.pop("__metadata__", {})
    blob = data[8 + header_len :]
    dtype_map = {"F32": np.float32, "F16": np.float16, "I8": np.int8}
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        s0, s1 = info["data_offsets"]
        arr = np.frombuffer(blob[s0:s1], dtype=dtype_map[info["dtype"]]).reshape(info["shape"])
        tensors[name] = arr.copy()
    return meta, tensors


def dequantize_state_dict(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    meta, raw = read_safetensors_raw(path)
    out: dict[str, np.ndarray] = {}
    for name, arr in raw.items():
        if name.endswith(".scale"):
            continue
        scale_name = f"{name}.scale"
        if arr.dtype == np.int8 and scale_name in raw:
            out[name] = arr.astype(np.float32) * raw[scale_name].astype(np.float32)[:, None]
        else:
            out[name] = arr.astype(np.float32)
    return meta, out


def save_mlx_q8(sd: dict[str, np.ndarray], cfg: dict, out_path: Path) -> None:
    packed: dict[str, mx.array] = {}
    for name, arr in sd.items():
        w = mx.array(arr, dtype=mx.float16)
        if arr.ndim == 2 and arr.shape[1] % 64 == 0 and name != "pos.weight":
            qw, scales, biases = mx.quantize(w, group_size=64, bits=8)
            packed[f"{name}.weight"] = qw
            packed[f"{name}.scales"] = scales
            packed[f"{name}.biases"] = biases
        else:
            packed[name] = w
    mx.eval(*packed.values())
    mx.save_safetensors(str(out_path), packed, metadata={"config": json.dumps(cfg)})


def main() -> None:
    base_path = MODELS_DIR / "neural_lm_base_int8.safetensors"
    dist_path = MODELS_DIR / "neural_lm_distilled_int8.safetensors"

    meta_base, sd_base = dequantize_state_dict(base_path)
    _, sd_dist = dequantize_state_dict(dist_path)
    cfg = json.loads(meta_base["config"])

    # Save vocab.json once
    vocab_path = MODELS_DIR / "vocab.json"
    vocab_path.write_text(meta_base["vocab"], encoding="utf-8")

    # 1. Pure base MLX q8
    base_q8 = MODELS_DIR / "neural_lm_base_mlx_q8.safetensors"
    save_mlx_q8(sd_base, cfg, base_q8)

    # 2. Conservative distilled blend (0.85 * base + 0.15 * distilled)
    beta = 0.15
    sd_blend = {k: (1.0 - beta) * sd_base[k] + beta * sd_dist[k] for k in sd_base}
    dist_q8 = MODELS_DIR / "neural_lm_distilled_mlx_q8.safetensors"
    save_mlx_q8(sd_blend, cfg, dist_q8)

    print("base_mlx_q8 bytes:", base_q8.stat().st_size, "sha256:", hashlib.sha256(base_q8.read_bytes()).hexdigest())
    print("distilled_mlx_q8 bytes:", dist_q8.stat().st_size, "sha256:", hashlib.sha256(dist_q8.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
