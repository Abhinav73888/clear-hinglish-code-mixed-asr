"""Split long audio into speech chunks at pauses (instead of blind 30 s cuts).

Uses Silero VAD when the `silero-vad` package is installed, otherwise a simple energy-based detector.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .config import SR

Span = Tuple[float, float]


def energy_vad(audio: np.ndarray, sr: int = SR, frame_ms: int = 30, threshold_db: float = 12.0,
               min_speech_s: float = 0.25, min_silence_s: float = 0.3, pad_s: float = 0.1) -> List[Span]:
    """Speech = frames louder than (noise floor + threshold_db)."""
    hop = int(sr * frame_ms / 1000)
    n = len(audio) // hop
    if n == 0:
        return []
    frames = audio[: n * hop].reshape(n, hop)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    floor, loud = np.percentile(db, 10), np.percentile(db, 95)
    # floor + margin, but never above "loud - 20 dB" (audio with little or no silence)
    thr = max(min(floor + threshold_db, loud - 20.0), loud - 50.0)
    speech = db > thr

    spans, start = [], None
    for i, s in enumerate(np.append(speech, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            spans.append([start * hop / sr, i * hop / sr])
            start = None
    merged: List[List[float]] = []
    for s, e in spans:                                   # close short pauses
        if merged and s - merged[-1][1] < min_silence_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    total = len(audio) / sr
    return [(max(0.0, s - pad_s), min(total, e + pad_s)) for s, e in merged if e - s >= min_speech_s]


def silero_vad(audio: np.ndarray, sr: int = SR) -> List[Span]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    global _SILERO
    try:
        model = _SILERO
    except NameError:
        model = _SILERO = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=sr, return_seconds=True,
                               min_silence_duration_ms=300, speech_pad_ms=100)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def _split_long(audio: np.ndarray, span: Span, max_s: float, sr: int) -> List[Span]:
    """Cut a span longer than max_s at its quietest point between 60 % and 100 % of max_s."""
    out, (s, e) = [], span
    while e - s > max_s:
        lo, hi = int((s + 0.6 * max_s) * sr), int((s + max_s) * sr)
        win = audio[lo:hi]
        hop = int(0.02 * sr)
        if len(win) >= hop:
            energy = np.convolve(win ** 2, np.ones(hop) / hop, mode="valid")
            cut = (lo + int(np.argmin(energy)) + hop // 2) / sr
        else:
            cut = s + max_s
        out.append((s, cut))
        s = cut
    out.append((s, e))
    return out


def segment_speech(audio: np.ndarray, sr: int = SR, max_s: float = 20.0, method: str = "auto",
                   join_gap_s: float = 0.5) -> List[Span]:
    """Return speech chunks of at most max_s seconds, joining neighbouring speech separated by short pauses."""
    if method == "auto":
        try:
            import silero_vad as _  # noqa: F401
            method = "silero"
        except ImportError:
            method = "energy"
    spans = silero_vad(audio, sr) if method == "silero" else energy_vad(audio, sr)
    if not spans:
        return []
    chunks: List[List[float]] = []
    for s, e in spans:
        if chunks and e - chunks[-1][0] <= max_s and s - chunks[-1][1] <= join_gap_s:
            chunks[-1][1] = e
        else:
            chunks.append([s, e])
    out: List[Span] = []
    for s, e in chunks:
        out.extend(_split_long(audio, (s, e), max_s, sr))
    return out
