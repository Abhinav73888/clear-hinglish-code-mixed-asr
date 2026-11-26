"""Pipeline, rescoring and app tests with fake models (fast, no downloads)."""
import numpy as np
import pytest

import clear_asr.pipeline as pl
from clear_asr.config import SR, ModelConfig
from clear_asr.metrics import CodeMixWER
from clear_asr.rescoring import NBest, tune_weights


def test_srt_format():
    t = pl.Transcript([pl.Segment(0.0, 1.5, "नमस्ते"), pl.Segment(61.25, 3725.0, "click")], 3725.0, 1.0, "m", False)
    assert t.text == "नमस्ते click"
    assert t.to_srt() == ("1\n00:00:00,000 --> 00:00:01,500\nनमस्ते\n\n"
                          "2\n00:01:01,250 --> 01:02:05,000\nclick\n")


def test_nbest_pick_and_tuning():
    nb = [NBest(["a b", "a b c"], am=[-1.0, -1.5], lm=[-5.0, -2.0])]
    assert nb[0].pick(0, 0) == "a b"            # acoustic only
    assert nb[0].pick(1.0, 0) == "a b c"        # LM pulls towards the second
    assert nb[0].pick(0, 0, lm_only=True) == "a b c"
    lam, gam, grid = tune_weights(nb, ["a b c"], CodeMixWER(), lm_weights=(0, 1), word_bonus=(0,))
    assert lam == 1 and grid[0][0] == 0.0


def test_model_config_roundtrip(tmp_path):
    ModelConfig(prompt="p", lm="gpt2", lm_weight=0.2, word_bonus=1.0).save(tmp_path)
    c = ModelConfig.load(tmp_path)
    assert (c.prompt, c.lm, c.lm_weight, c.word_bonus, c.language) == ("p", "gpt2", 0.2, 1.0, "hi")
    assert ModelConfig.load(tmp_path / "missing").prompt is None


class FakeASR:
    supports_nbest = True

    def __init__(self, *a, **k):
        self.prompt, self.calls = None, []

    def set_prompt(self, p):
        self.prompt = p

    def __call__(self, audios, num_beams=None):
        self.calls.append((len(audios), self.prompt))
        return [f"chunk{len(a) // SR}s" for a in audios]


def test_transcriber_chunks_and_restores_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(pl, "load_asr", lambda *a, **k: FakeASR())
    t = pl.Transcriber(str(tmp_path), batch_size=2, max_segment_s=20, vad="energy")  # noise is not speech to Silero
    rng = np.random.default_rng(0)
    speech = lambda s: (0.5 * rng.standard_normal(int(s * SR))).astype(np.float32)
    silence = lambda s: np.zeros(int(s * SR), np.float32) + 1e-5
    audio = np.concatenate([speech(3), silence(2), speech(5), silence(2), speech(45)])
    res = t.transcribe(audio, prompt="custom prompt")
    assert len(res.segments) >= 4 and all(s.end - s.start <= 20.01 for s in res.segments)
    assert all(p == "custom prompt" for _, p in t.asr.calls)
    assert t.asr.prompt is None                      # prompt override does not leak into the next call
    assert res.duration == pytest.approx(57.0, abs=0.01)


def test_app_builds_without_loading_a_model():
    gr = pytest.importorskip("gradio")
    from clear_asr import app

    demo = app.build_demo()
    assert isinstance(demo, gr.Blocks) and app._transcriber is None
