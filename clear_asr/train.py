"""Fine-tune Whisper on MUCS (full FT, frozen-encoder FE, optionally with the descriptive prompt).

    clear-train --data-root /content --out models/whisper_small_fe_prompt --freeze-encoder --prompt

Decoder sequence:  [<|startofprev|> prompt…] <|startoftranscript|> <|hi|> <|transcribe|> <|notimestamps|> text… <|endoftext|>
decoder_input_ids = seq[:-1], labels = seq[1:]; prompt, <|startoftranscript|> and padding are masked (-100).
<|endoftext|> is learned, so the model knows when to stop.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .audio import try_load_audio
from .config import PROMPT_1, SR, ModelConfig, default_device
from .data import load_split, split_by_recording, subsample


class WhisperTrainSet(torch.utils.data.Dataset):
    def __init__(self, samples: List[Dict], proc, prompt: Optional[str] = None, language: str = "hi",
                 max_len: int = 448, verbose: bool = True):
        tok = proc.tokenizer
        self.fe = proc.feature_extractor
        self.prefix = tok.convert_tokens_to_ids(
            ["<|startoftranscript|>", f"<|{language}|>", "<|transcribe|>", "<|notimestamps|>"])
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.prompt = [int(i) for i in proc.get_prompt_ids(prompt)] if prompt else []
        text_ids = tok([s["transcript"] for s in samples], add_special_tokens=False).input_ids if samples else []
        budget = max_len - len(self.prompt) - len(self.prefix) - 1
        self.items = [(s, ids) for s, ids in zip(samples, text_ids) if s["dur"] <= 30.0 and 0 < len(ids) <= budget]
        if verbose:
            print(f"[train set] kept {len(self.items)}/{len(samples)} (dropped >30 s audio or labels over "
                  f"{budget} tokens); prompt tokens: {len(self.prompt)}")

    def __len__(self):
        return len(self.items)

    def encode_labels(self, ids: List[int]):
        seq = self.prompt + self.prefix + list(ids) + [self.eot]
        labels = seq[1:]
        labels[: len(self.prompt)] = [-100] * len(self.prompt)
        return seq[:-1], labels

    def __getitem__(self, i, _tries=0):
        s, ids = self.items[i]
        audio = try_load_audio(s["audio_path"], s["start"], s["end"])
        if audio is None:
            if _tries >= 10:
                raise RuntimeError("10 unreadable segments in a row: check the audio files")
            return self.__getitem__((i + 1) % len(self.items), _tries + 1)   # never train on silence
        feats = self.fe(audio, sampling_rate=SR, return_tensors="np").input_features[0]
        dec, labels = self.encode_labels(ids)
        return {"input_features": feats, "decoder_input_ids": dec, "labels": labels}


@dataclass
class WhisperCollator:
    pad_id: int

    def __call__(self, batch):
        feats = torch.stack([torch.as_tensor(b["input_features"]) for b in batch])
        L = max(len(b["decoder_input_ids"]) for b in batch)
        dec = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["decoder_input_ids"])
            dec[i, :n] = torch.tensor(b["decoder_input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
        return {"input_features": feats, "decoder_input_ids": dec, "labels": lab}


def train(train_samples, dev_samples, out_dir: str, base_model: str = "openai/whisper-small",
          freeze_encoder: bool = True, prompt: Optional[str] = None, lr: float = 1e-5, max_steps: int = 4000,
          batch_size: int = 16, grad_accum: int = 1, warmup_steps: int = 500, eval_steps: int = 500,
          num_workers: int = 2, seed: int = 42, early_stop: int = 0) -> str:
    from transformers import (EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                              WhisperProcessor, set_seed)

    set_seed(seed)
    out = Path(out_dir)
    if (out / "config.json").exists():
        print(f"[train] {out} already exists, skipping (delete it to retrain)")
        return str(out)
    device = default_device()
    proc = WhisperProcessor.from_pretrained(base_model)
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    g = model.generation_config
    g.language, g.task, g.forced_decoder_ids = "hi", "transcribe", None
    model.config.use_cache = False
    if freeze_encoder:
        model.freeze_encoder()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] {out.name}: {n_trainable / 1e6:.1f}M trainable, frozen encoder={freeze_encoder}, "
          f"prompt={'yes' if prompt else 'no'}, lr={lr}, steps={max_steps}, device={device}")

    train_ds = WhisperTrainSet(train_samples, proc, prompt)
    dev_ds = WhisperTrainSet(dev_samples, proc, prompt)
    ckpt = out.parent / (out.name + "_ckpt")
    args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt), per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum, learning_rate=lr, warmup_steps=warmup_steps, max_steps=max_steps,
        weight_decay=0.01, lr_scheduler_type="linear", fp16=(device == "cuda"),
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=50, report_to="none", dataloader_num_workers=num_workers, remove_unused_columns=False,
        label_names=["labels"], seed=seed,
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                             data_collator=WhisperCollator(proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")),
                             callbacks=[EarlyStoppingCallback(early_stop)] if early_stop else None)
    resume = ckpt.exists() and any(ckpt.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)

    model.config.use_cache = True
    trainer.save_model(str(out))
    proc.save_pretrained(str(out))
    proc.feature_extractor.save_pretrained(str(out))   # preprocessor_config.json, needed by CTranslate2
    ModelConfig(language="hi", prompt=prompt, base_model=base_model).save(out)
    (out / "train_config.json").write_text(json.dumps(dict(
        base_model=base_model, freeze_encoder=freeze_encoder, prompt=prompt, lr=lr, max_steps=max_steps,
        effective_batch=batch_size * grad_accum, n_train=len(train_ds), n_dev=len(dev_ds),
        best_dev_loss=trainer.state.best_metric, steps_done=trainer.state.global_step, seed=seed), indent=2))
    print(f"[train] saved {out} | best dev loss {trainer.state.best_metric}")
    return str(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder with train/ (Kaldi-style transcripts/)")
    p.add_argument("--out", required=True, help="output model folder")
    p.add_argument("--base-model", default="openai/whisper-small")
    p.add_argument("--freeze-encoder", action="store_true", help="FE: train the decoder only")
    p.add_argument("--prompt", nargs="?", const=PROMPT_1, default=None,
                   help="train with a descriptive prompt (default text: the paper's Prompt-1)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--dev-fraction", type=float, default=0.03)
    p.add_argument("--max-dev", type=int, default=300)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop", type=int, default=0,
                   help="stop when dev loss has not improved for this many evaluations (0 = never)")
    a = p.parse_args(argv)

    tr, dev = split_by_recording(load_split(a.data_root, "train"), a.dev_fraction, a.seed)
    train(subsample(tr, a.max_train, a.seed), subsample(dev, a.max_dev, a.seed), a.out, a.base_model,
          a.freeze_encoder, a.prompt, a.lr, a.max_steps, a.batch_size, a.grad_accum, a.warmup_steps,
          a.eval_steps, a.workers, a.seed, a.early_stop)


if __name__ == "__main__":
    main()
