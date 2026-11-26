"""Offline WeType ASR (wtlocal) ported to Python + Apple MLX GPU Neural Accelerators.

Based on `J3n5en/voicekey` (`crates/wtlocal`, Apache-2.0 License):
  - `.xnet` binary tensor table parser
  - HTK-style 40-dim log-mel FBank + 50-frame causal sliding-mean CMS
  - 3-layer Conv2D frontend + 40-layer Pre-Norm Transformer + CTC greedy decoder

Model files (`*.xnet` + `dict.decoder.utf8.txt`) are downloaded strictly on-demand
to `~/Library/Application Support/NeuralIME/asr/wtoffline/` for local offline
personal use and are never committed or distributed.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
import time
import urllib.request
import wave
import zipfile
from pathlib import Path

import mlx.core as mx
import numpy as np

WTL_APK_URL = "https://download.z.weixin.qq.com/publish_words/v1/ime_asr_decoder_model/20260710220526250_ime_asr_decoder_model.apk"
WTL_APK_MD5 = "28386481eb94ff73b28ee3949c0cf690"

DEFAULT_WTL_DIR = Path.home() / "Library" / "Application Support" / "NeuralIME" / "asr" / "wtoffline"

# Architecture constants matching wtlocal/src/model.rs
D_MODEL = 512
N_HEADS = 8
HEAD_DIM = D_MODEL // N_HEADS
FF_DIM = 2048
N_LAYERS = 40
F1, F2, F3 = 32, 64, 192
FLAT_DIM = F3 * 20

# FBank constants matching wtlocal/src/fbank.rs
WIN = 400
HOP = 160
NFFT = 512
NCH = 39
DIM = NCH + 1
CMS_WIN = 50
TAIL_SILENCE_FRAMES = 50

PUNCT_CHARS = set("，。？！、,.?!")


def unpack_wtoffline(apk_path: Path, out_dir: Path) -> Path:
    tmp = out_dir.with_suffix(".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    inner_zip = tmp / "inner.zip"
    with zipfile.ZipFile(apk_path, "r") as z_outer:
        with z_outer.open("ime_asr_decoder_model.zip") as src, inner_zip.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(inner_zip, "r") as z_inner:
        for info in z_inner.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name.endswith(".xnet") or name == "dict.decoder.utf8.txt":
                with z_inner.open(info) as src, (tmp / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    inner_zip.unlink(missing_ok=True)
    if not (tmp / "dict.decoder.utf8.txt").is_file():
        raise RuntimeError("Unpacked wtoffline archive is missing dict.decoder.utf8.txt")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir


def ensure_wtoffline_model(model_dir: Path = DEFAULT_WTL_DIR) -> Path:
    if model_dir.exists() and (model_dir / "dict.decoder.utf8.txt").is_file() and any(model_dir.glob("*.xnet")):
        return model_dir
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    apk_tmp = model_dir.parent / "wt_model_download.apk.tmp"
    urllib.request.urlretrieve(WTL_APK_URL, apk_tmp)
    md5 = hashlib.md5(apk_tmp.read_bytes()).hexdigest()
    if md5 != WTL_APK_MD5:
        apk_tmp.unlink(missing_ok=True)
        raise RuntimeError(f"wtoffline APK MD5 mismatch: {md5} != {WTL_APK_MD5}")
    unpack_wtoffline(apk_tmp, model_dir)
    apk_tmp.unlink(missing_ok=True)
    return model_dir


def _elem_size(dtype: int) -> int | None:
    if dtype in (6, 2, 3):
        return 1
    if dtype in (4, 5):
        return 2
    if dtype in (1, 7, 8, 11):
        return 4
    if dtype in (9, 10, 12):
        return 8
    return None


def _try_parse_chain(data: bytes, pos: int) -> dict[str, tuple[int, float | None, tuple[int, ...], int, int]] | None:
    n_bytes = len(data)
    p = pos
    out: dict[str, tuple[int, float | None, tuple[int, ...], int, int]] = {}
    while True:
        if p + 4 > n_bytes:
            return None
        name_len = struct.unpack_from("<I", data, p)[0]
        p += 4
        if name_len == 0:
            rest = data[p:]
            if len(rest) <= 16 and all(b == 0 for b in rest) and len(out) > 100:
                return out
            return None
        if name_len > 256 or p + name_len > n_bytes:
            return None
        try:
            name = data[p : p + name_len].decode("utf-8")
        except UnicodeDecodeError:
            return None
        p += name_len
        if p + 28 > n_bytes:
            return None
        dtype, quant, _, _, _, ns, _ = struct.unpack_from("<7I", data, p)
        p += 28
        es = _elem_size(dtype)
        if es is None or ns > 4096 or p + ns * 4 + 4 > n_bytes:
            return None
        scale = struct.unpack_from("<f", data, p)[0] if (quant != 0 and ns > 0) else None
        p += ns * 4
        nz = struct.unpack_from("<I", data, p)[0]
        p += 4
        if p + nz + 4 > n_bytes:
            return None
        p += nz
        nd = struct.unpack_from("<I", data, p)[0]
        p += 4
        if nd > 8 or p + nd * 4 + 4 > n_bytes:
            return None
        dims = struct.unpack_from(f"<{nd}I", data, p)
        p += nd * 4
        blen = struct.unpack_from("<I", data, p)[0]
        p += 4
        prod = 1
        for d in dims:
            prod *= d
        if blen != prod * es or p + blen > n_bytes:
            return None
        out[name] = (dtype, scale, dims, p, blen)
        p += blen


def parse_xnet(data: bytes) -> dict[str, tuple[int, float | None, tuple[int, ...], int, int]]:
    if data[:4] != b"XNET":
        raise ValueError("Not a valid XNET file")
    p = 8
    n = len(data)
    while p < n - 4:
        # Look for u32 length 1..128 in little endian: [len, 0, 0, 0]
        idx = data.find(b"\x00\x00\x00", p + 1)
        if idx == -1:
            break
        at = idx - 1
        name_len = data[at]
        if 1 <= name_len <= 128 and at + 4 + name_len <= n:
            raw_name = data[at + 4 : at + 4 + name_len]
            if all(33 <= b <= 126 for b in raw_name):
                parsed = _try_parse_chain(data, at)
                if parsed is not None:
                    return parsed
        p = at + 1
    raise ValueError("Could not locate XNET tensor table")


class _HTKFBankExtractor:
    def __init__(self) -> None:
        self.ham = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(WIN, dtype=np.float64) / (WIN - 1))
        mel_hi = 1127.0 * math.log(1.0 + 8000.0 / 700.0)
        cf = np.array([mel_hi * i / (NCH + 1) for i in range(1, NCH + 2)], dtype=np.float64)
        self.mel_mat = np.zeros((NFFT // 2, NCH), dtype=np.float64)
        for k in range(1, NFFT // 2 + 1):
            m = 1127.0 * math.log(1.0 + (k * 16000.0 / NFFT) / 700.0)
            c = int(np.sum(cf < m))
            if c == 0:
                self.mel_mat[k - 1, 0] = m / cf[0]
            elif c < NCH:
                w = (cf[c] - m) / (cf[c] - cf[c - 1])
                self.mel_mat[k - 1, c - 1] = w
                self.mel_mat[k - 1, c] = 1.0 - w
            elif c == NCH:
                self.mel_mat[k - 1, NCH - 1] = (cf[NCH] - m) / (cf[NCH] - cf[NCH - 1])

    def extract(self, pcm_i16: np.ndarray, pad_silence: int = TAIL_SILENCE_FRAMES) -> np.ndarray:
        if len(pcm_i16) < WIN:
            return np.zeros((0, DIM), dtype=np.float32)
        n_frames = (len(pcm_i16) - WIN) // HOP + 1
        # Strided view [n_frames, WIN]
        stride = pcm_i16.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            pcm_i16, shape=(n_frames, WIN), strides=(HOP * stride, stride)
        ).astype(np.float64)

        energy = np.sum(frames * frames, axis=1)
        pe = np.empty_like(frames)
        pe[:, 0] = frames[:, 0] * (1.0 - 0.97)
        pe[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        windowed = pe * self.ham[None, :]

        spec = np.fft.rfft(windowed, n=NFFT, axis=1)
        # Bins 1..256 (matching wtlocal/src/fbank.rs)
        power = np.abs(spec[:, 1 : NFFT // 2 + 1]) ** 2
        mel_e = power @ self.mel_mat

        raw_feats = np.empty((n_frames, DIM), dtype=np.float64)
        raw_feats[:, :NCH] = np.log(np.maximum(mel_e, 1.0))
        raw_feats[:, NCH] = np.log(np.maximum(energy, 1e-10))

        # Causal 50-frame sliding-mean CMS subtraction matching wtlocal/src/fbank.rs
        csum = np.vstack([np.zeros((1, DIM), dtype=np.float64), np.cumsum(raw_feats, axis=0)])
        idx = np.arange(1, n_frames + 1)
        starts = np.maximum(0, idx - CMS_WIN)
        counts = (idx - starts)[:, None]
        means = (csum[idx] - csum[starts]) / counts
        normed = (raw_feats - means).astype(np.float32)

        if pad_silence > 0:
            sil = np.zeros((1, DIM), dtype=np.float64)
            sil[0, NCH] = math.log(1e-10)
            last_mean = means[-1:]
            sil_norm = (sil - last_mean).astype(np.float32)
            normed = np.vstack([normed, np.repeat(sil_norm, pad_silence, axis=0)])

        return normed


class WTLocalMLXModel:
    """Apple M5 MLX GPU inference engine for WeType offline `.xnet` ASR."""

    def __init__(self, model_dir: Path = DEFAULT_WTL_DIR) -> None:
        self.model_dir = Path(model_dir)
        xnets = list(self.model_dir.glob("*.xnet"))
        if not xnets:
            raise FileNotFoundError(f"No .xnet model found in {self.model_dir}")
        raw = xnets[0].read_bytes()
        recs = parse_xnet(raw)

        def _f32(name: str) -> mx.array:
            dtype, _, dims, off, blen = recs[name]
            assert dtype == 11
            arr = np.frombuffer(raw, dtype="<f4", count=blen // 4, offset=off).reshape(dims).copy()
            return mx.array(arr, dtype=mx.float16)

        def _q_fp16(name: str, transpose: bool = True) -> mx.array:
            dtype, scale, dims, off, blen = recs[f"{name}.weight_quantized_s8"]
            assert dtype == 6 and scale is not None
            arr = np.frombuffer(raw, dtype=np.int8, count=blen, offset=off).reshape(dims)
            if len(dims) == 3 and dims[2] == 1:
                arr = arr[:, :, 0]
            fp16 = (arr.astype(np.float32) * float(scale)).astype(np.float16)
            if transpose:
                fp16 = fp16.T
            return mx.array(fp16)

        # Conv weights stored as [O, I, kH, kW] -> MLX conv2d expects [O, kH, kW, I]
        self.c1_w = mx.transpose(_f32("frontend.conv2d.weight"), (0, 2, 3, 1))
        self.c2_w = mx.transpose(_f32("frontend.conv2d_1.weight"), (0, 2, 3, 1))
        self.c3_w = mx.transpose(_f32("frontend.conv2d_2.weight"), (0, 2, 3, 1))

        self.lin_w = _q_fp16("frontend.linear", transpose=True)
        self.lin_b = _f32("frontend.linear.bias")

        self.layers = []
        for i in range(N_LAYERS):
            p = f"layers.{i}"
            self.layers.append({
                "pn_w": _f32(f"{p}.prior_norm.weight"),
                "pn_b": _f32(f"{p}.prior_norm.bias"),
                "mn_w": _f32(f"{p}.middle_norm.weight"),
                "mn_b": _f32(f"{p}.middle_norm.bias"),
                "q_w": _q_fp16(f"{p}.attention.q_conv", transpose=True),
                "k_w": _q_fp16(f"{p}.attention.k_conv", transpose=True),
                "v_w": _q_fp16(f"{p}.attention.v_conv", transpose=True),
                "o_w": _q_fp16(f"{p}.attention.output_transform_conv", transpose=True),
                "f1_w": _q_fp16(f"{p}.feed_forward.filter_conv", transpose=True),
                "f1_b": _f32(f"{p}.feed_forward.filter_conv.bias"),
                "f2_w": _q_fp16(f"{p}.feed_forward.output_conv", transpose=True),
                "f2_b": _f32(f"{p}.feed_forward.output_conv.bias"),
            })

        self.out_w = _q_fp16("output_conv", transpose=True)
        self.out_b = _f32("output_conv.bias")

        vocab_lines = (self.model_dir / "dict.decoder.utf8.txt").read_text(encoding="utf-8").splitlines()
        self.vocab = [ln.split(" ")[1] if len(ln.split(" ")) >= 2 else "" for ln in vocab_lines]
        self.fbank = _HTKFBankExtractor()

        # Materialize weights on M5 GPU
        mx.eval(self.c1_w, self.c2_w, self.c3_w, self.lin_w, self.lin_b, self.out_w, self.out_b)

    def _forward_ids(self, feats: np.ndarray) -> list[int]:
        t = feats.shape[0]
        if t < 5:
            return []
        t1 = (t - 5) // 5 + 1

        x = mx.array(feats, dtype=mx.float16)[None, :, :, None]  # [1, T, 40, 1]
        y1 = mx.maximum(mx.conv2d(x, self.c1_w, stride=(1, 1), padding=(2, 2)), 0.0)  # [1, T, 40, 32]

        # Match wtlocal conv2: ti*5 + i - 1 for ti in 0..t1-1, i in 0..6
        y1_p = mx.pad(y1, [(0, 0), (1, 1), (3, 3), (0, 0)])
        need_t = (t1 - 1) * 5 + 7
        if y1_p.shape[1] < need_t:
            y1_p = mx.pad(y1_p, [(0, 0), (0, need_t - y1_p.shape[1]), (0, 0), (0, 0)])
        else:
            y1_p = y1_p[:, :need_t, :, :]
        y2 = mx.maximum(mx.conv2d(y1_p, self.c2_w, stride=(5, 1), padding=(0, 0)), 0.0)  # [1, t1, 40, 64]
        y2_pad = mx.pad(y2, [(0, 0), (0, 0), (0, 1), (0, 0)])  # [1, t1, 41, 64] (W2=41)

        # Match wtlocal conv3: time pad (1, 1), freq pad (0, 0), stride (1, 2) -> [1, t1, 20, 192]
        y2_tpad = mx.pad(y2_pad, [(0, 0), (1, 1), (0, 0), (0, 0)])
        y3 = mx.maximum(mx.conv2d(y2_tpad, self.c3_w, stride=(1, 2), padding=(0, 0)), 0.0)  # [1, t1, 20, 192]

        # Channel-major flatten matching model.rs: y[o * 20 + f]
        y3_flat = mx.transpose(y3[0], (0, 2, 1)).reshape(t1, FLAT_DIM)
        h = y3_flat @ self.lin_w + self.lin_b  # [t1, 512]

        for lyr in self.layers:
            y = mx.fast.layer_norm(h, lyr["pn_w"], lyr["pn_b"], eps=1e-6)
            q = (y @ lyr["q_w"]).reshape(1, t1, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            k = (y @ lyr["k_w"]).reshape(1, t1, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            v = (y @ lyr["v_w"]).reshape(1, t1, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            attn_flat = attn.transpose(0, 2, 1, 3).reshape(t1, D_MODEL)
            h = h + (attn_flat @ lyr["o_w"])

            m = mx.fast.layer_norm(h, lyr["mn_w"], lyr["mn_b"], eps=1e-6)
            f = m @ lyr["f1_w"] + lyr["f1_b"]
            # Tanh-GELU matching kernels.rs
            f32 = f.astype(mx.float32)
            f = (0.5 * f32 * (1.0 + mx.tanh(0.7978846 * (f32 + 0.044715 * f32 * f32 * f32)))).astype(mx.float16)
            h = h + (f @ lyr["f2_w"] + lyr["f2_b"])

        logits = h @ self.out_w + self.out_b
        ids = mx.argmax(logits, axis=-1)
        mx.eval(ids)
        return [int(x) for x in ids.tolist()]

    def _ctc_decode(self, ids: list[int]) -> str:
        out: list[str] = []
        prev = -1
        for i in ids:
            if i != prev and i != 0:
                tok = self.vocab[i] if 0 <= i < len(self.vocab) else ""
                if tok == "<UNK>":
                    pass
                elif tok == "<SPACE>":
                    out.append(" ")
                elif len(tok) > 1 and tok.startswith("|"):
                    if out and out[-1] and out[-1][-1].isascii() and out[-1][-1].isalnum():
                        out.append(" ")
                    out.append(tok[1:])
                else:
                    out.append(tok)
            prev = i
        s = "".join(out)
        # tidy() matching stream.rs
        chars = list(s)
        while chars and chars[0] in PUNCT_CHARS:
            chars.pop(0)
        cleaned: list[str] = []
        for idx, ch in enumerate(chars):
            if ch in PUNCT_CHARS and idx + 1 < len(chars) and chars[idx + 1] in PUNCT_CHARS:
                continue
            cleaned.append(ch)
        return "".join(cleaned)

    def transcribe_pcm(self, pcm_i16: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        feats = self.fbank.extract(pcm_i16, pad_silence=TAIL_SILENCE_FRAMES)
        ids = self._forward_ids(feats)
        txt = self._ctc_decode(ids)
        return txt, round((time.perf_counter() - t0) * 1000.0, 2)

    def transcribe_wav(self, wav_path: str | Path) -> tuple[str, float]:
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        return self.transcribe_pcm(pcm)
