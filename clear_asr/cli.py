"""Transcribe a file from the command line.

    clear-transcribe talk.mp3 --model you/whisper-small-mucs-fe-prompt [--accurate] [--srt out.srt] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import Transcriber


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--backend", default="auto", choices=["auto", "transformers", "faster-whisper"])
    p.add_argument("--accurate", action="store_true", help="N-best + LLM rescoring")
    p.add_argument("--lm", default=None)
    p.add_argument("--num-beams", type=int, default=5)
    p.add_argument("--srt", default=None)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)

    t = Transcriber(a.model, backend=a.backend, lm=a.lm, num_beams=a.num_beams)
    res = t.transcribe(a.audio, rescore=a.accurate)
    print(res.text)
    print(f"\n[{res.duration:.1f}s audio, {res.elapsed:.1f}s, {len(res.segments)} segments]")
    if a.srt:
        Path(a.srt).write_text(res.to_srt(), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
