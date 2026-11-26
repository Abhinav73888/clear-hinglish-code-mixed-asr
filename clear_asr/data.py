"""MUCS 2021 (Kaldi-style) data loading: <root>/<split>/transcripts/{wav.scp, text, segments}."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def load_split(root: str, split: str, verbose: bool = True) -> List[Dict]:
    split_dir = Path(root) / split
    tdir = split_dir / "transcripts"

    wav_map = {}
    for line in open(tdir / "wav.scp", encoding="utf-8"):
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            p = Path(parts[1])
            wav_map[parts[0]] = str(p if p.is_absolute() else split_dir / p)

    text_map = {}
    for line in open(tdir / "text", encoding="utf-8"):
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            text_map[parts[0]] = parts[1].strip()

    samples, miss_audio, miss_text = [], 0, 0
    for line in open(tdir / "segments", encoding="utf-8"):
        parts = line.strip().split()
        if len(parts) != 4:
            continue
        utt, wav_id, start, end = parts
        if wav_id not in wav_map or not Path(wav_map[wav_id]).exists():
            miss_audio += 1
            continue
        if utt not in text_map:
            miss_text += 1
            continue
        start, end = float(start), float(end)
        samples.append(dict(utt_id=utt, wav_id=wav_id, audio_path=wav_map[wav_id], start=start, end=end,
                            dur=end - start, transcript=text_map[utt]))
    if not samples:
        raise ValueError(f"no samples loaded from {tdir}")
    if verbose:
        d = np.array([s["dur"] for s in samples])
        print(f"[{split}] {len(samples)} segments, {d.sum() / 3600:.1f} h, median {np.median(d):.1f}s, "
              f"max {d.max():.1f}s, >30s: {(d > 30).sum()} | missing audio {miss_audio}, missing text {miss_text}")
    return samples


def split_by_recording(samples: List[Dict], frac: float, seed: int = 42):
    """Train/dev split by whole recordings, so nothing leaks between them."""
    recs = sorted({s["wav_id"] for s in samples})
    random.Random(seed).shuffle(recs)
    dev = set(recs[: max(1, int(round(len(recs) * frac)))])
    return [s for s in samples if s["wav_id"] not in dev], [s for s in samples if s["wav_id"] in dev]


def subsample(samples: List[Dict], n: Optional[int], seed: int = 42) -> List[Dict]:
    """Random (not first-N) subset, in original order."""
    if n is None or n >= len(samples):
        return samples
    idx = sorted(random.Random(seed).sample(range(len(samples)), n))
    return [samples[i] for i in idx]
