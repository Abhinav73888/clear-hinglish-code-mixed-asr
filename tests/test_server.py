"""Web app API tests with a fake transcriber (fast, no model downloads)."""
import io
import threading
import time

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import clear_asr.pipeline as pl  # noqa: E402
from clear_asr.config import SR  # noqa: E402
from clear_asr.server import Settings, create_app  # noqa: E402


class FakeASR:
    supports_nbest = False
    device = "cpu"

    def __init__(self, gate=None):
        self.prompt, self.prompts, self.gate = None, [], gate

    def set_prompt(self, p):
        self.prompt = p

    def __call__(self, audios, num_beams=None):
        if self.gate is not None:
            self.gate.wait(5)
        self.prompts.append(self.prompt)
        return [f"नमस्ते click {len(a) // SR}s" for a in audios]


def make_client(tmp_path, monkeypatch, gate=None, **settings):
    asr = FakeASR(gate)
    monkeypatch.setattr(pl, "load_asr", lambda *a, **k: asr)
    factory = lambda: pl.Transcriber(str(tmp_path), batch_size=1, vad="energy")
    app = create_app(Settings(model=str(tmp_path), preload=False, **settings), factory)
    return TestClient(app), asr


def wav_bytes(seconds=6.0):
    rng = np.random.default_rng(0)
    speech = (0.5 * rng.standard_normal(int(2 * SR))).astype(np.float32)
    gap = np.full(int(1 * SR), 1e-5, np.float32)
    audio = np.concatenate([speech, gap, speech, gap])[: int(seconds * SR)]
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV")
    return buf.getvalue()


def wait(client, job_id, until=("done", "error", "cancelled"), timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/transcriptions/{job_id}").json()
        if j["status"] in until:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job stuck: {j}")


def test_full_flow_and_exports(tmp_path, monkeypatch):
    client, asr = make_client(tmp_path, monkeypatch)
    assert client.get("/api/health").json()["status"] == "ok"
    info = client.get("/api/info").json()
    assert info["state"] == "not loaded" and info["max_audio_s"] == 600

    r = client.post("/api/transcriptions", files={"file": ("talk.wav", wav_bytes(), "audio/wav")},
                    data={"beams": "2", "prompt": "custom"})
    assert r.status_code == 202, r.text
    j = wait(client, r.json()["id"])
    assert j["status"] == "done" and j["result"]["text"].startswith("नमस्ते")
    assert len(j["segments"]) == 2 and j["result"]["duration"] == pytest.approx(6.0, abs=0.01)
    assert asr.prompts and set(asr.prompts) == {"custom"} and asr.prompt is None
    assert client.get("/api/info").json()["state"] == "ready"

    srt = client.get(f"/api/transcriptions/{j['id']}/srt")
    assert srt.status_code == 200 and srt.text.startswith("1\n00:00:00,000 --> ")
    assert 'filename="talk.srt"' in srt.headers["content-disposition"]
    assert client.get(f"/api/transcriptions/{j['id']}/vtt").text.startswith("WEBVTT\n")
    assert client.get(f"/api/transcriptions/{j['id']}/json").json()["segments"]
    assert client.get(f"/api/transcriptions/{j['id']}/pdf").status_code == 404


def test_accurate_mode_falls_back_without_nbest(tmp_path, monkeypatch):
    client, _ = make_client(tmp_path, monkeypatch)
    r = client.post("/api/transcriptions", files={"file": ("a.wav", wav_bytes(), "audio/wav")},
                    data={"accurate": "true"})
    j = wait(client, r.json()["id"])
    assert j["status"] == "done" and j["accurate"] is False and j["notes"]


def test_rejects_bad_input(tmp_path, monkeypatch):
    client, _ = make_client(tmp_path, monkeypatch, max_audio_s=3)
    assert client.post("/api/transcriptions", files={"file": ("a.wav", wav_bytes(), "audio/wav")}).status_code == 413
    assert client.post("/api/transcriptions", files={"file": ("a.wav", b"", "audio/wav")}).status_code == 400
    bad = client.post("/api/transcriptions", files={"file": ("a.mp3", b"not audio at all" * 100, "audio/mpeg")})
    assert bad.status_code == 400 and "Could not read" in bad.json()["detail"]
    assert client.post("/api/transcriptions", files={"file": ("a.wav", wav_bytes(2), "audio/wav")},
                       data={"beams": "99"}).status_code == 422
    assert client.get("/api/transcriptions/nope").status_code == 404


def test_cancel_running_job(tmp_path, monkeypatch):
    gate = threading.Event()
    client, _ = make_client(tmp_path, monkeypatch, gate=gate)
    jid = client.post("/api/transcriptions", files={"file": ("a.wav", wav_bytes(), "audio/wav")}).json()["id"]
    wait(client, jid, until=("running",))
    assert client.delete(f"/api/transcriptions/{jid}").status_code == 200
    gate.set()
    j = wait(client, jid)
    assert j["status"] == "cancelled" and "result" not in j
    assert client.get(f"/api/transcriptions/{jid}/txt").status_code == 409


def test_serves_web_app(tmp_path, monkeypatch):
    client, _ = make_client(tmp_path, monkeypatch)
    page = client.get("/")
    assert page.status_code == 200 and "CLEAR" in page.text and "app.js" in page.text
    for f in ("app.js", "style.css", "manifest.webmanifest", "sw.js", "icon.svg", "icon-192.png"):
        assert client.get(f"/{f}").status_code == 200, f


def test_vtt_format():
    t = pl.Transcript([pl.Segment(0.0, 1.5, "नमस्ते"), pl.Segment(2.0, 3.0, "")], 3.0, 1.0, "m", False)
    assert t.to_vtt() == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nनमस्ते\n"
