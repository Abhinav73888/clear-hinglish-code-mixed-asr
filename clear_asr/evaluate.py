"""Evaluate a Whisper model on a MUCS split and write per-utterance outputs + S/P/T-WER.

    clear-eval --data-root /content --model openai/whisper-small --name "Whisper ZS" --language none
    clear-eval --data-root /content --model models/whisper_small_fe_prompt --name "Whisper FE + prompt"
    clear-eval --data-root /content --model models/whisper_small_fe_prompt --name CLEAR --rescore --tune --save-weights

Outputs (in --out-dir): <name>.csv (utt_id, ref, hyp), results.json (all systems), nbest_*.jsonl (rescoring cache).
Every reference is scored: unreadable audio or failed decoding counts as an empty hypothesis.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from tqdm.auto import tqdm

from .audio import try_load_audio
from .config import DEFAULT_LM, SR, ModelConfig
from .data import load_split, split_by_recording, subsample
from .metrics import CodeMixWER
from .model import load_asr
from .rescoring import LMScorer, NBest, score_nbest, tune_weights


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class ResultStore:
    def __init__(self, out_dir: str):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.dir / "results.json"
        self.summary = json.loads(self.summary_path.read_text()) if self.summary_path.exists() else {}

    def read(self, name: str) -> Dict[str, str]:
        p = self.dir / f"{slug(name)}.csv"
        if not p.exists():
            return {}
        with open(p, encoding="utf-8", newline="") as f:
            return {r["utt_id"]: r["hyp"] for r in csv.DictReader(f)}

    def append(self, name: str, rows: List[Dict], overwrite: bool = False) -> None:
        p = self.dir / f"{slug(name)}.csv"
        if overwrite and p.exists():
            p.unlink()
        new = not p.exists()
        with open(p, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["utt_id", "ref", "hyp"])
            if new:
                w.writeheader()
            w.writerows(rows)

    def score(self, name: str, samples: List[Dict], metrics: CodeMixWER, extra: Dict = None) -> Dict:
        hyps = self.read(name)
        res = metrics.compute_all([s["transcript"] for s in samples], [hyps.get(s["utt_id"], "") for s in samples])
        res.update(extra or {})
        self.summary[name] = res
        self.summary_path.write_text(json.dumps(self.summary, indent=2, ensure_ascii=False))
        print(f"{name:<30} S-WER {res['S-WER']:>7}  P-WER {res['P-WER']:>7}  T-WER {res['T-WER']:>7}  "
              f"({res['n_utts']} utts, {res['empty_hyps']} empty)")
        return res


def _batches(samples, size):
    for k in range(0, len(samples), size):
        chunk = samples[k:k + size]
        yield chunk, [try_load_audio(s["audio_path"], s["start"], s["end"]) for s in chunk]


def _free_gpu():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _nbest_safe(asr, lm, audios, n_best):
    try:
        return score_nbest(asr, lm, audios, n_best)
    except Exception as e:                           # e.g. OOM: one by one, an empty N-best only as a last resort
        print(f"[N-best] batch failed ({e}); retrying one by one")
        _free_gpu()
        out = []
        for a in audios:
            try:
                out += score_nbest(asr, lm, [a], n_best)
            except Exception as e2:
                print(f"[N-best] segment failed: {e2}")
                _free_gpu()
                out.append(NBest([""], [0.0], [0.0], [0]))
        return out


def run_system(name, samples, transcribe_fn, store: ResultStore, batch_size: int = 16):
    done = {u for u, h in store.read(name).items() if h.strip()}   # empty ones (e.g. earlier OOM) are retried
    todo = [s for s in samples if s["utt_id"] not in done]
    if todo:
        print(f"[{name}] transcribing {len(todo)} segments ({len(samples) - len(todo)} cached)")
    for chunk, audios in tqdm(_batches(todo, batch_size), total=-(-len(todo) // batch_size), desc=name):
        ok = [i for i, a in enumerate(audios) if a is not None]
        hyps = [""] * len(chunk)
        try:
            for i, h in zip(ok, transcribe_fn([audios[i] for i in ok]) if ok else []):
                hyps[i] = h
        except Exception as e:                       # e.g. OOM: retry one by one, never drop a segment
            print(f"[{name}] batch failed ({e}); retrying one by one")
            _free_gpu()
            for i in ok:
                try:
                    hyps[i] = transcribe_fn([audios[i]])[0]
                except Exception as e2:
                    print(f"[{name}] {chunk[i]['utt_id']}: {e2}")
                    _free_gpu()
        store.append(name, [dict(utt_id=s["utt_id"], ref=s["transcript"], hyp=h) for s, h in zip(chunk, hyps)])


def build_nbest(asr, lm, samples, cache_path: Path, n_best: int, batch_size: int) -> List[NBest]:
    cache = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            cache[r.pop("utt_id")] = NBest(**{k: r[k] for k in ("cands", "am", "lm", "nw")})
    todo = [s for s in samples if s["utt_id"] not in cache]
    with open(cache_path, "a", encoding="utf-8") as f:
        for chunk, audios in tqdm(_batches(todo, batch_size), total=-(-len(todo) // batch_size),
                                  desc=f"N-best {cache_path.stem}"):
            ok = [i for i, a in enumerate(audios) if a is not None]
            scored = dict(zip(ok, _nbest_safe(asr, lm, [audios[i] for i in ok], n_best))) if ok else {}
            for i, s in enumerate(chunk):
                nb = scored.get(i, NBest([""], [0.0], [0.0], [0]))
                cache[s["utt_id"]] = nb
                f.write(json.dumps(dict(utt_id=s["utt_id"], **nb.to_dict()), ensure_ascii=False) + "\n")
    return [cache[s["utt_id"]] for s in samples]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--model", required=True, help="HF model id or local folder")
    p.add_argument("--name", required=True, help="system name in the results table")
    p.add_argument("--backend", default="auto", choices=["auto", "transformers", "faster-whisper"])
    p.add_argument("--language", default=None, help="'hi' (default from model config) or 'none' for auto-detect")
    p.add_argument("--prompt", default=None, help="override the model's prompt; 'none' disables it")
    p.add_argument("--num-beams", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=225, help="decoding length cap (transformers back-end)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-eval", type=int, default=None, help="random subset of the split (default: all)")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--rescore", action="store_true", help="CLEAR: N-best + LLM rescoring")
    p.add_argument("--lm", default=None, help=f"LLM scorer (default: model config or {DEFAULT_LM})")
    p.add_argument("--n-best", type=int, default=5)
    p.add_argument("--tune", action="store_true", help="tune λ, γ on a dev split carved from train")
    p.add_argument("--save-weights", action="store_true", help="write tuned λ, γ into the model's clear_config.json")
    p.add_argument("--lm-weight", type=float, default=None)
    p.add_argument("--word-bonus", type=float, default=None)
    p.add_argument("--dev-fraction", type=float, default=0.03)
    p.add_argument("--max-dev", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    cfg = ModelConfig.load(a.model)
    language = cfg.language if a.language is None else (None if a.language.lower() == "none" else a.language)
    prompt = cfg.prompt if a.prompt is None else (None if a.prompt.lower() == "none" else a.prompt)
    samples = subsample(load_split(a.data_root, a.split), a.max_eval, a.seed)
    metrics, store = CodeMixWER(), ResultStore(a.out_dir)
    asr = load_asr(a.model, a.backend, language, prompt, a.num_beams)
    if hasattr(asr, "max_new_tokens"):
        asr.max_new_tokens = a.max_new_tokens

    if not a.rescore:
        run_system(a.name, samples, asr, store, a.batch_size)
        store.score(a.name, samples, metrics, dict(model=a.model, language=language, prompt=bool(prompt)))
        return

    lm_name = a.lm or cfg.lm or DEFAULT_LM
    lm = LMScorer(lm_name)
    tag = slug(f"{Path(a.model).name}_{lm_name}")
    lam = a.lm_weight if a.lm_weight is not None else (cfg.lm_weight if cfg.lm == lm_name else 0.0)
    gam = a.word_bonus if a.word_bonus is not None else (cfg.word_bonus if cfg.lm == lm_name else 0.0)
    if a.tune:
        _, dev = split_by_recording(load_split(a.data_root, "train", verbose=False), a.dev_fraction, a.seed)
        dev = subsample(dev, a.max_dev, a.seed)
        dev_nb = build_nbest(asr, lm, dev, store.dir / f"nbest_dev_{tag}.jsonl", a.n_best, a.batch_size)
        lam, gam, grid = tune_weights(dev_nb, [s["transcript"] for s in dev], metrics)
        top = next(w for w, l, g in grid if l == 0 and g == 0)
        print(f"[tune] dev P-WER: top beam {top} -> rescored {grid[0][0]} with λ={lam}, γ={gam}")
        if a.save_weights:
            if not Path(a.model).is_dir():
                raise SystemExit("--save-weights needs a local model folder")
            cfg.lm, cfg.lm_weight, cfg.word_bonus = lm_name, lam, gam
            cfg.save(a.model)
            print(f"[tune] saved λ, γ to {Path(a.model) / 'clear_config.json'}")

    test_nb = build_nbest(asr, lm, samples, store.dir / f"nbest_{a.split}_{tag}.jsonl", a.n_best, a.batch_size)
    for name, hyps, extra in [(a.name, [nb.pick(lam, gam) for nb in test_nb], dict(lm_weight=lam, word_bonus=gam)),
                              (f"{a.name} (LM only)", [nb.pick(0, 0, lm_only=True) for nb in test_nb], {})]:
        store.append(name, [dict(utt_id=s["utt_id"], ref=s["transcript"], hyp=h) for s, h in zip(samples, hyps)],
                     overwrite=True)
        store.score(name, samples, metrics, dict(model=a.model, lm=lm_name, **extra))


if __name__ == "__main__":
    main()
