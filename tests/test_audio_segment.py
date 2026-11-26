import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clear_asr.audio import AudioError, load_audio
from clear_asr.config import SR
from clear_asr.segment import energy_vad, segment_speech

DATA = Path(__file__).parent / "data"


def _tone(sec, sr=SR, f=220.0, amp=0.5):
    t = np.arange(int(sec * sr)) / sr
    rng = np.random.default_rng(0)
    return (amp * np.sin(2 * np.pi * f * t) * (1 + 0.3 * rng.standard_normal(len(t)))).astype(np.float32)


def _silence(sec, sr=SR):
    return (1e-4 * np.random.default_rng(1).standard_normal(int(sec * sr))).astype(np.float32)


def test_partial_read_and_resample(tmp_path):
    p = tmp_path / "x.wav"
    sf.write(p, _tone(4.0, sr=8000), 8000)
    a = load_audio(str(p), start=1.0, end=3.0)
    assert abs(len(a) - 2 * SR) <= 2 and np.abs(a).max() == pytest.approx(1.0)


def test_stereo_is_downmixed(tmp_path):
    p = tmp_path / "s.wav"
    sf.write(p, np.stack([_tone(1), _tone(1)], axis=1), SR)
    assert load_audio(str(p)).ndim == 1


def test_too_short_raises(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, _tone(0.01), SR)
    with pytest.raises(AudioError):
        load_audio(str(p))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_mp3_via_ffmpeg(tmp_path):
    mp3 = tmp_path / "a.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(DATA / "tutorial_en.wav"), str(mp3)], check=True)
    a = load_audio(str(mp3))
    ref = load_audio(str(DATA / "tutorial_en.wav"))
    assert abs(len(a) - len(ref)) < 0.2 * SR


def test_energy_vad_finds_speech_regions():
    audio = np.concatenate([_silence(1), _tone(2), _silence(1.5), _tone(1), _silence(1)])
    spans = energy_vad(audio)
    assert len(spans) == 2
    (s1, e1), (s2, e2) = spans
    assert abs(s1 - 1.0) < 0.2 and abs(e1 - 3.0) < 0.2 and abs(s2 - 4.5) < 0.2 and abs(e2 - 5.5) < 0.2


def test_long_speech_is_split_below_max():
    audio = np.concatenate([_tone(45), _silence(0.5)])
    spans = segment_speech(audio, max_s=20, method="energy")
    assert len(spans) >= 3 and all(e - s <= 20.01 for s, e in spans)
    assert spans[0][0] < 0.2 and spans[-1][1] > 44.5


def test_short_pauses_are_joined():
    audio = np.concatenate([_silence(0.5), _tone(2), _silence(0.4), _tone(2), _silence(0.5)])
    assert len(segment_speech(audio, max_s=20, method="energy")) == 1


def test_silero_on_real_speech():
    pytest.importorskip("silero_vad")
    audio = load_audio(str(DATA / "tutorial_en.wav"))
    spans = segment_speech(audio, method="silero")
    assert spans and spans[0][0] < 1.0 and spans[-1][1] > len(audio) / SR - 1.0
