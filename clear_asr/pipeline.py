"""End-to-end transcription of a file or array: VAD segmentation → batched decoding → optional rescoring."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Union

import numpy as np

from .audio import load_audio, prepare
from .config import DEFAULT_LM, SR, ModelConfig
from .model import load_asr
from .rescoring import LMScorer, Rescorer
from .segment import segment_speech

# Used only when a model has no tuned weights in clear_config.json.
UNTUNED_LM_WEIGHT, UNTUNED_WORD_BONUS = 0.3, 1.0
_UNSET = object()


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    segments: List[Segment]
    duration: float
    elapsed: float
    model: str
    rescored: bool

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments if s.text).strip()

    def to_dict(self) -> dict:
        return dict(text=self.text, duration=self.duration, elapsed=self.elapsed, model=self.model,
                    rescored=self.rescored, segments=[asdict(s) for s in self.segments])

    def to_srt(self) -> str:
        blocks = [f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{s.text}\n"
                  for i, s in enumerate((s for s in self.segments if s.text), 1)]
        return "\n".join(blocks)

    def to_vtt(self) -> str:
        blocks = [f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{s.text}\n" for s in self.segments if s.text]
        return "\n".join(["WEBVTT\n", *blocks])


def _ts(t: float, sep: str) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


class Transcriber:
    def __init__(self, model_id: str, backend: str = "auto", device: Optional[str] = None, num_beams: int = 5,
                 max_segment_s: float = 20.0, batch_size: int = 8, lm: Optional[str] = None, vad: str = "auto"):
        self.model_id = model_id
        self.cfg = ModelConfig.load(model_id)
        self.asr = load_asr(model_id, backend, self.cfg.language, self.cfg.prompt, num_beams, device)
        self.device, self.max_segment_s, self.batch_size, self.vad = device, max_segment_s, batch_size, vad
        self.lm_name = lm or self.cfg.lm or DEFAULT_LM
        self._rescorer: Optional[Rescorer] = None

    @property
    def can_rescore(self) -> bool:
        return getattr(self.asr, "supports_nbest", False)

    @property
    def rescoring_is_tuned(self) -> bool:
        return self.cfg.lm is not None and self.cfg.lm == self.lm_name

    def rescorer(self) -> Rescorer:
        if self._rescorer is None:
            lam, gam = ((self.cfg.lm_weight, self.cfg.word_bonus) if self.rescoring_is_tuned
                        else (UNTUNED_LM_WEIGHT, UNTUNED_WORD_BONUS))
            self._rescorer = Rescorer(self.asr, LMScorer(self.lm_name, self.device), lam, gam)
        return self._rescorer

    def transcribe(self, audio: Union[str, np.ndarray], rescore: bool = False, prompt=_UNSET,
                   num_beams: Optional[int] = None,
                   progress: Optional[Callable[[float, str], None]] = None,
                   on_segments: Optional[Callable[[List[Segment]], None]] = None) -> Transcript:
        """progress(fraction, message) and on_segments(segments so far) are called after every batch;
        either may raise to abort (the server uses this for cancellation)."""
        t0 = time.time()
        audio = load_audio(audio) if isinstance(audio, str) else prepare(audio)
        duration = len(audio) / SR
        if rescore and not self.can_rescore:
            raise ValueError("rescoring needs the transformers back-end")

        old_prompt = self.asr.prompt
        if prompt is not _UNSET:
            self.asr.set_prompt(prompt)
        try:
            if hasattr(self.asr, "transcribe_full"):               # faster-whisper: own VAD + long-form
                if progress:
                    progress(0.0, "Transcribing")
                segs = [Segment(round(s, 2), round(e, 2), t) for s, e, t in self.asr.transcribe_full(audio, num_beams)]
                if on_segments:
                    on_segments(segs)
            else:
                segs = self._transcribe_chunks(audio, rescore, num_beams, progress, on_segments)
        finally:
            self.asr.set_prompt(old_prompt)
        return Transcript(segs, round(duration, 2), round(time.time() - t0, 2), self.model_id, rescore)

    def _transcribe_chunks(self, audio, rescore, num_beams, progress, on_segments=None) -> List[Segment]:
        if progress:
            progress(0.0, "Finding speech")
        spans = segment_speech(audio, SR, max_s=self.max_segment_s, method=self.vad)
        if progress:
            progress(0.0, f"0/{len(spans)} segments")
        fn = self.rescorer() if rescore else self.asr
        segs: List[Segment] = []
        for k in range(0, len(spans), self.batch_size):
            batch = spans[k:k + self.batch_size]
            chunks = [audio[int(s * SR):int(e * SR)] for s, e in batch]
            for (s, e), text in zip(batch, fn(chunks, num_beams=num_beams)):
                segs.append(Segment(round(s, 2), round(e, 2), text))
            if on_segments:
                on_segments(list(segs))
            if progress:
                progress(min(1.0, (k + len(batch)) / len(spans)), f"{k + len(batch)}/{len(spans)} segments")
        return segs
