"""Real-model tests. Run with:  pytest -m slow
Golden regression test (optional): set CLEAR_GOLDEN_DIR to a folder of <name>.wav + <name>.txt pairs,
CLEAR_MODEL to the model under test and CLEAR_GOLDEN_MAX_WER (default 40) to the allowed P-WER.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def transcriber():
    from clear_asr.pipeline import Transcriber

    return Transcriber(os.environ.get("CLEAR_MODEL", "openai/whisper-small"), num_beams=2)


def test_transformers_backend_english(transcriber):
    from clear_asr.metrics import CodeMixWER

    res = transcriber.transcribe(str(DATA / "tutorial_en.wav"))
    # A non-fine-tuned model forced to <|hi|> often writes English in Devanagari (तूटर्याल), so compare
    # through the T-WER phonetic key rather than the spelling.
    m = CodeMixWER()
    keys = {m.phonetic_key(w) for w in m.punct_norm(res.text)}
    assert m.phonetic_key("tutorial") in keys and m.phonetic_key("password") in keys, res.text
    assert res.segments and res.segments[0].start < 1.0


def test_rescoring_runs(transcriber):
    transcriber.lm_name = "gpt2"
    res = transcriber.transcribe(str(DATA / "tutorial_hi_en.wav"), rescore=True)
    assert res.rescored and res.text


@pytest.mark.skipif(shutil.which("ct2-transformers-converter") is None, reason="ctranslate2 not installed")
def test_faster_whisper_backend(tmp_path):
    from clear_asr.pipeline import Transcriber

    out = tmp_path / "whisper-small-ct2"
    subprocess.run(["ct2-transformers-converter", "--model", "openai/whisper-small", "--output_dir", str(out),
                    "--quantization", "int8", "--copy_files", "tokenizer.json", "preprocessor_config.json"],
                   check=True, capture_output=True)
    t = Transcriber(str(out))
    assert type(t.asr).__name__ == "FasterWhisperASR" and not t.can_rescore
    res = t.transcribe(str(DATA / "tutorial_en.wav"))
    assert res.text and res.segments


@pytest.mark.skipif(not os.environ.get("CLEAR_GOLDEN_DIR"), reason="CLEAR_GOLDEN_DIR not set")
def test_golden_wer(transcriber):
    from clear_asr.metrics import CodeMixWER

    d = Path(os.environ["CLEAR_GOLDEN_DIR"])
    wavs = sorted(d.glob("*.wav"))
    refs = [w.with_suffix(".txt").read_text(encoding="utf-8").strip() for w in wavs]
    hyps = [transcriber.transcribe(str(w)).text for w in wavs]
    wer = CodeMixWER().compute_all(refs, hyps)["P-WER"]
    assert wer <= float(os.environ.get("CLEAR_GOLDEN_MAX_WER", "40")), f"P-WER {wer}"
