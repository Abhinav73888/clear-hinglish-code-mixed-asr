"""CLEAR rescoring: beam-search N-best → score = AM + λ·LM + γ·words → best candidate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import default_device


class LMScorer:
    def __init__(self, name: str, device: Optional[str] = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.device = device or default_device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    @torch.no_grad()
    def logprob(self, texts: Sequence[str]) -> List[float]:
        """Sum of token log-probabilities of each text (conditioned on BOS/EOS)."""
        seqs = [[self.bos] + self.tok(t, add_special_tokens=False).input_ids[:511] for t in texts]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        ids, att = ids.to(self.device), att.to(self.device)
        logp = self.model(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
        tok_lp = logp[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1) * att[:, 1:]
        return tok_lp.sum(1).tolist()


@dataclass
class NBest:
    cands: List[str]
    am: List[float]
    lm: List[float]
    nw: List[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.nw:
            self.nw = [len(c.split()) for c in self.cands]

    def pick(self, lam: float, gam: float, lm_only: bool = False) -> str:
        scores = self.lm if lm_only else [a + lam * l + gam * n for a, l, n in zip(self.am, self.lm, self.nw)]
        return self.cands[int(np.argmax(scores))]

    def to_dict(self) -> Dict:
        return dict(cands=self.cands, am=self.am, lm=self.lm, nw=self.nw)


def score_nbest(asr, lm: LMScorer, audios: List[np.ndarray], n_best: int = 5) -> List[NBest]:
    if not getattr(asr, "supports_nbest", False):
        raise ValueError("rescoring needs the transformers back-end (faster-whisper has no N-best)")
    out = []
    for audio, cands in zip(audios, asr.nbest(audios, n_best=n_best)):
        cands = list(dict.fromkeys(c for c in cands if c.strip()))   # dedupe, keep beam order
        if not cands:
            out.append(NBest([""], [0.0], [0.0], [0]))
            continue
        out.append(NBest(cands, asr.acoustic_logprob(audio, cands), lm.logprob(cands)))
    return out


def tune_weights(nbests: List[NBest], refs: List[str], metrics,
                 lm_weights=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0),
                 word_bonus=(0.0, 0.5, 1.0, 2.0, 3.0)) -> Tuple[float, float, List[Tuple[float, float, float]]]:
    """Grid search of (λ, γ) on a dev set by P-WER. Returns best λ, γ and the full grid."""
    grid = []
    for lam in lm_weights:
        for gam in word_bonus:
            hyps = [nb.pick(lam, gam) for nb in nbests]
            grid.append((metrics.corpus(refs, hyps, "P")["wer"], lam, gam))
    grid.sort()
    return grid[0][1], grid[0][2], grid


class Rescorer:
    """Wraps an ASR model + LM; callable like the ASR (list of audios → list of texts)."""

    def __init__(self, asr, lm: LMScorer, lm_weight: float, word_bonus: float, n_best: int = 5):
        self.asr, self.lm, self.lam, self.gam, self.n_best = asr, lm, lm_weight, word_bonus, n_best

    def __call__(self, audios: List[np.ndarray], num_beams: Optional[int] = None) -> List[str]:
        return [nb.pick(self.lam, self.gam) for nb in score_nbest(self.asr, self.lm, audios, self.n_best)]
