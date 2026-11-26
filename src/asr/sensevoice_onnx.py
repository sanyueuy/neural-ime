"""Offline SenseVoice-Small Int8 ASR via sherpa-onnx (Apple Silicon arm64)."""

from __future__ import annotations

import shutil
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)
SENSEVOICE_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
DEFAULT_SV_DIR = Path.home() / "Library" / "Application Support" / "NeuralIME" / "asr" / "sensevoice"


def ensure_sensevoice_model(model_dir: Path = DEFAULT_SV_DIR) -> Path:
    if (model_dir / "model.int8.onnx").is_file() and (model_dir / "tokens.txt").is_file():
        return model_dir
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    tar_tmp = model_dir.parent / "sensevoice_int8.tar.bz2.tmp"
    urllib.request.urlretrieve(SENSEVOICE_URL, tar_tmp)

    extract_tmp = model_dir.parent / "sv_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_tmp, "r:bz2") as tf:
        tf.extractall(extract_tmp)
    tar_tmp.unlink(missing_ok=True)

    src_sub = extract_tmp / SENSEVOICE_DIR_NAME
    if not (src_sub / "model.int8.onnx").is_file():
        raise RuntimeError("Extracted SenseVoice archive missing model.int8.onnx")
    if model_dir.exists():
        shutil.rmtree(model_dir)
    src_sub.rename(model_dir)
    shutil.rmtree(extract_tmp, ignore_errors=True)
    return model_dir


class SenseVoiceONNXModel:
    def __init__(self, model_dir: Path = DEFAULT_SV_DIR, num_threads: int = 4) -> None:
        self.model_dir = Path(model_dir)
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(self.model_dir / "model.int8.onnx"),
            tokens=str(self.model_dir / "tokens.txt"),
            num_threads=num_threads,
            language="zh",
            use_itn=True,
            provider="cpu",
        )

    def transcribe_pcm(self, pcm_i16: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        samples = pcm_i16.astype(np.float32) / 32768.0
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        self.recognizer.decode_stream(stream)
        txt = stream.result.text.strip()
        return txt, round((time.perf_counter() - t0) * 1000.0, 2)

    def transcribe_wav(self, wav_path: str | Path) -> tuple[str, float]:
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        return self.transcribe_pcm(pcm)
