"""Audio loading: any format, any sample rate, optional [start, end) window, returned as float32 mono 16 kHz."""
from __future__ import annotations

import shutil
import subprocess
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .config import SR


class AudioError(ValueError):
    pass


_sr_cache: dict[str, int] = {}


def _read_soundfile(path: str, start: Optional[float], end: Optional[float]) -> tuple[np.ndarray, int]:
    if path not in _sr_cache:
        _sr_cache[path] = sf.info(path).samplerate
    orig = _sr_cache[path]
    a = int(round(start * orig)) if start is not None else 0
    b = int(round(end * orig)) if end is not None else None
    audio, _ = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    return audio.mean(axis=1), orig


def _read_ffmpeg(path: str, start: Optional[float], end: Optional[float], sr: int) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise AudioError(f"cannot decode {path}: install ffmpeg for mp3/m4a/video input")
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if end is not None:
        cmd += ["-t", f"{end - (start or 0.0):.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg failed on {path}: {proc.stderr.decode(errors='ignore').strip()[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path: str, start: Optional[float] = None, end: Optional[float] = None, sr: int = SR,
               normalize: bool = True, min_seconds: float = 0.1) -> np.ndarray:
    """Reads only the requested window. Raises AudioError if the audio is unreadable or too short."""
    path = str(path)
    try:
        audio, orig = _read_soundfile(path, start, end)
        if orig != sr:
            audio = torchaudio.functional.resample(torch.from_numpy(audio), orig, sr).numpy()
    except AudioError:
        raise
    except Exception:
        audio = _read_ffmpeg(path, start, end, sr)       # mp3, m4a, mp4, webm, ...
    return prepare(audio, sr=sr, normalize=normalize, min_seconds=min_seconds)


def prepare(audio: np.ndarray, sr: int = SR, normalize: bool = True, min_seconds: float = 0.1) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1 if audio.shape[-1] <= 8 else 0)
    if len(audio) < int(min_seconds * sr):
        raise AudioError(f"audio too short ({len(audio) / sr:.2f}s)")
    if not np.isfinite(audio).all():
        raise AudioError("audio contains NaN/Inf")
    if normalize:
        peak = float(np.abs(audio).max())
        if peak > 0:
            audio = audio / peak
    return audio.astype(np.float32)


def try_load_audio(*args, **kwargs) -> Optional[np.ndarray]:
    try:
        return load_audio(*args, **kwargs)
    except Exception as e:
        print(f"[audio] {args[0] if args else ''}: {e}")
        return None
