"""Constants and the per-model config file (clear_config.json) that travels with a trained model."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

import torch

SR = 16000
CLEAR_CONFIG = "clear_config.json"
DEFAULT_LM = "Qwen/Qwen2.5-0.5B"

PROMPT_1 = (
    "This transcript is a code-switched text. Mix of devnagri and english words are present. "
    "Text is related to tutorials on academic or technical subjects."
)


def default_device() -> str:
    env = os.environ.get("CLEAR_DEVICE")
    if env:
        return env
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():       # Apple GPU: ~4x faster than CPU for whisper-small
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    """How a model must be decoded. Saved next to the weights so serving matches training."""

    language: Optional[str] = "hi"
    prompt: Optional[str] = None
    lm: Optional[str] = None          # LLM used for rescoring (None = no tuned rescoring)
    lm_weight: float = 0.0            # λ in  score = AM + λ·LM + γ·words
    word_bonus: float = 0.0           # γ
    base_model: Optional[str] = None
    notes: Optional[str] = None

    def save(self, model_dir: str | Path) -> None:
        Path(model_dir, CLEAR_CONFIG).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, model_id: str | Path) -> "ModelConfig":
        """Reads clear_config.json from a local folder or a Hugging Face Hub repo; defaults if absent."""
        path = Path(model_id) / CLEAR_CONFIG
        data = None
        if path.exists():
            data = json.loads(path.read_text())
        elif not Path(model_id).exists():
            try:
                from huggingface_hub import hf_hub_download

                data = json.loads(Path(hf_hub_download(str(model_id), CLEAR_CONFIG)).read_text())
            except Exception:
                data = None
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
