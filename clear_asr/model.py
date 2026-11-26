"""Whisper back-ends.

* WhisperASR         – Hugging Face transformers. Supports prompts, N-best lists and acoustic scoring
                       (needed for CLEAR rescoring). Used for training/evaluation and "accurate" serving.
* FasterWhisperASR   – CTranslate2 (faster-whisper). ~4x faster, int8 on CPU, no N-best → no rescoring.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from .config import SR, default_device


class WhisperASR:
    supports_nbest = True

    def __init__(self, name_or_dir: str, language: Optional[str] = "hi", prompt: Optional[str] = None,
                 num_beams: int = 5, max_new_tokens: int = 225, device: Optional[str] = None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device or default_device()
        self.proc = WhisperProcessor.from_pretrained(name_or_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(name_or_dir).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.model.generation_config.forced_decoder_ids = None
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens
        self.language = language
        self.set_prompt(prompt)

    # ---------------- configuration ----------------
    def set_prompt(self, prompt: Optional[str]) -> None:
        self.prompt = prompt.strip() if prompt and prompt.strip() else None
        self.prompt_ids = (torch.tensor(self.proc.get_prompt_ids(self.prompt), device=self.device)
                           if self.prompt else None)

    @property
    def prefix_ids(self) -> List[int]:
        toks = ["<|startoftranscript|>"] + ([f"<|{self.language}|>"] if self.language else [])
        return self.proc.tokenizer.convert_tokens_to_ids(toks + ["<|transcribe|>", "<|notimestamps|>"])

    @property
    def eot_id(self) -> int:
        return self.proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")

    # ---------------- decoding ----------------
    def features(self, audios):
        f = self.proc.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
        return f.to(self.device, dtype=self.model.dtype)

    def _gen_kwargs(self, n_best: int = 1, num_beams: Optional[int] = None):
        beams = max(num_beams or self.num_beams, n_best)
        kw = dict(task="transcribe", num_beams=beams, num_return_sequences=n_best, do_sample=False,
                  max_new_tokens=self.max_new_tokens)
        if self.language:
            kw["language"] = self.language
        if self.prompt_ids is not None:
            kw["prompt_ids"] = self.prompt_ids
        return kw

    def _decode(self, ids) -> List[str]:
        if not torch.is_tensor(ids):
            ids = ids["sequences"]
        out = []
        for t in self.proc.batch_decode(ids, skip_special_tokens=True):
            t = t.strip()
            if self.prompt and t.startswith(self.prompt):            # older transformers keep the prompt
                t = t[len(self.prompt):].strip()
            out.append(t)
        return out

    @torch.no_grad()
    def nbest(self, audios: List[np.ndarray], n_best: int = 5, num_beams: Optional[int] = None) -> List[List[str]]:
        audios = [a[: 30 * SR] for a in audios]
        texts = self._decode(self.model.generate(self.features(audios), **self._gen_kwargs(n_best, num_beams)))
        return [texts[i * n_best:(i + 1) * n_best] for i in range(len(audios))]

    @torch.no_grad()
    def transcribe_long(self, audio: np.ndarray) -> str:
        """Whisper's own sequential long-form decoding (> 30 s)."""
        inp = self.proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt", truncation=False,
                                          padding="longest", return_attention_mask=True)
        kw = self._gen_kwargs(1)
        kw.update(return_timestamps=True, condition_on_prev_tokens=False,
                  attention_mask=inp.attention_mask.to(self.device))
        ids = self.model.generate(inp.input_features.to(self.device, dtype=self.model.dtype), **kw)
        return " ".join(self._decode(ids)).strip()

    def __call__(self, audios: List[np.ndarray], num_beams: Optional[int] = None) -> List[str]:
        out: List[Optional[str]] = [None] * len(audios)
        short = [i for i, a in enumerate(audios) if len(a) <= 30 * SR]
        if short:
            for i, c in zip(short, self.nbest([audios[i] for i in short], 1, num_beams)):
                out[i] = c[0]
        for i, a in enumerate(audios):
            if out[i] is None:
                out[i] = self.transcribe_long(a)
        return out  # type: ignore[return-value]

    # ---------------- scoring ----------------
    @torch.no_grad()
    def acoustic_logprob(self, audio: np.ndarray, texts: List[str]) -> List[float]:
        """log P(text | audio, prompt), by teacher forcing. Scores text tokens + <|endoftext|>."""
        tok = self.proc.tokenizer
        ctx = ([int(i) for i in self.prompt_ids.tolist()] if self.prompt_ids is not None else []) + self.prefix_ids
        seqs = [(ctx + tok(t, add_special_tokens=False).input_ids + [self.eot_id])[:448] for t in texts]
        L = max(map(len, seqs))
        dec = torch.full((len(seqs), L), self.eot_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L - 1))
        for i, s in enumerate(seqs):
            dec[i, : len(s)] = torch.tensor(s)
            mask[i, len(ctx) - 1: len(s) - 1] = 1
        dec, mask = dec.to(self.device), mask.to(self.device)
        enc = self.model.model.encoder(self.features([audio[: 30 * SR]])).last_hidden_state
        logits = self.model(encoder_outputs=(enc.expand(len(seqs), -1, -1),), decoder_input_ids=dec[:, :-1]).logits
        lp = logits.float().log_softmax(-1).gather(-1, dec[:, 1:, None]).squeeze(-1)
        return (lp * mask).sum(1).tolist()


class FasterWhisperASR:
    """CTranslate2 model directory (convert with scripts/convert_ct2.sh)."""

    supports_nbest = False

    def __init__(self, model_dir: str, language: Optional[str] = "hi", prompt: Optional[str] = None,
                 num_beams: int = 5, device: Optional[str] = None, compute_type: str = "default"):
        from faster_whisper import WhisperModel

        dev = device or default_device()
        self.model = WhisperModel(model_dir, device="cuda" if dev == "cuda" else "cpu", compute_type=compute_type)
        self.language, self.num_beams = language, num_beams
        self.set_prompt(prompt)

    def set_prompt(self, prompt: Optional[str]) -> None:
        self.prompt = prompt.strip() if prompt and prompt.strip() else None

    def transcribe_full(self, audio: np.ndarray, num_beams: Optional[int] = None):
        """Long audio with faster-whisper's built-in Silero VAD. Returns [(start, end, text)]."""
        segs, _ = self.model.transcribe(audio, language=self.language, task="transcribe",
                                        beam_size=num_beams or self.num_beams, initial_prompt=self.prompt,
                                        vad_filter=True, condition_on_previous_text=False)
        return [(s.start, s.end, s.text.strip()) for s in segs]

    def __call__(self, audios: List[np.ndarray], num_beams: Optional[int] = None) -> List[str]:
        out = []
        for a in audios:
            segs, _ = self.model.transcribe(a, language=self.language, task="transcribe",
                                            beam_size=num_beams or self.num_beams, initial_prompt=self.prompt,
                                            vad_filter=False, without_timestamps=True,
                                            condition_on_previous_text=False)
            out.append(" ".join(s.text.strip() for s in segs).strip())
        return out


def is_ct2_model(model_id: str) -> bool:
    p = Path(model_id)
    return (p / "model.bin").exists() or str(model_id).rstrip("/").endswith("-ct2")


def load_asr(model_id: str, backend: str = "auto", language: Optional[str] = "hi", prompt: Optional[str] = None,
             num_beams: int = 5, device: Optional[str] = None):
    if backend == "auto":
        backend = "faster-whisper" if is_ct2_model(model_id) else "transformers"
    if backend == "faster-whisper":
        return FasterWhisperASR(model_id, language, prompt, num_beams, device)
    if backend == "transformers":
        return WhisperASR(model_id, language, prompt, num_beams, device=device)
    raise ValueError(f"unknown backend {backend!r}")
