"""Gradio demo (the main app is clear_asr/server.py, `clear-server`): upload or record Hindi-English audio, get a transcript, segment timestamps and an .srt file.

Environment variables:
    CLEAR_MODEL        HF Hub id or local folder (default: openai/whisper-small, i.e. not fine-tuned)
    CLEAR_BACKEND      auto | transformers | faster-whisper
    CLEAR_LM           LLM for "accurate mode" (default: from the model's clear_config.json, else Qwen2.5-0.5B)
    CLEAR_MAX_AUDIO_S  longest accepted audio in seconds (default 600)
    CLEAR_DEVICE       cuda | mps | cpu (default: cuda, else mps, else cpu)
    GRADIO_SERVER_NAME / GRADIO_SERVER_PORT are read by Gradio itself.
"""
from __future__ import annotations

import inspect
import os
import tempfile
import threading

import gradio as gr

from .audio import AudioError, load_audio
from .config import PROMPT_1, SR, default_device
from .pipeline import Transcriber

MODEL = os.environ.get("CLEAR_MODEL", "openai/whisper-small")
BACKEND = os.environ.get("CLEAR_BACKEND", "auto")
LM = os.environ.get("CLEAR_LM") or None
MAX_AUDIO_S = float(os.environ.get("CLEAR_MAX_AUDIO_S", "600"))

_lock = threading.Lock()
_transcriber: Transcriber | None = None


def get_transcriber() -> Transcriber:
    global _transcriber
    with _lock:
        if _transcriber is None:
            _transcriber = Transcriber(MODEL, backend=BACKEND, lm=LM)
        return _transcriber


def _fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def _textbox(**kw):
    params = inspect.signature(gr.Textbox).parameters
    if "buttons" in params:            # gradio >= 6
        kw["buttons"] = ["copy"]
    elif "show_copy_button" in params:  # gradio 4/5
        kw["show_copy_button"] = True
    return gr.Textbox(**kw)


def transcribe(audio_path, accurate, prompt, beams, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Upload or record some audio first.")
    try:
        audio = load_audio(audio_path)
    except AudioError as e:
        raise gr.Error(f"Could not read the audio: {e}")
    if len(audio) / SR > MAX_AUDIO_S:
        raise gr.Error(f"Audio is {len(audio) / SR:.0f}s long; the limit is {MAX_AUDIO_S:.0f}s.")

    progress(0, desc="Loading model")
    t = get_transcriber()
    note = ""
    if accurate and not t.can_rescore:
        gr.Warning("Accurate mode needs the transformers back-end; running the fast mode instead.")
        accurate = False
    if accurate and not t.rescoring_is_tuned:
        note = " (rescoring weights not tuned for this model)"
    if accurate:
        progress(0, desc=f"Loading {t.lm_name}")
        t.rescorer()

    res = t.transcribe(audio, rescore=bool(accurate), prompt=prompt, num_beams=int(beams),
                       progress=lambda f, d: progress(f, desc=d))
    with tempfile.NamedTemporaryFile("w", suffix=".srt", delete=False, encoding="utf-8") as f:
        f.write(res.to_srt())
    rows = [[_fmt(s.start), _fmt(s.end), s.text] for s in res.segments]
    info = (f"**{res.duration:.1f}s** audio transcribed in **{res.elapsed:.1f}s** · model `{res.model}` · "
            f"{'accurate mode (LLM rescoring)' + note if accurate else 'fast mode'} · {len(rows)} segments")
    return res.text or "(no speech detected)", rows, f.name, info


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CLEAR: Hindi-English ASR", delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# CLEAR: Hindi-English code-switched speech recognition\n"
            "Whisper fine-tuned on MUCS 2021 (spoken tutorials), with a descriptive prompt and optional "
            "LLM rescoring. Works best on technical tutorial-style speech.\n\n"
            f"Model: `{MODEL}`. Uploaded audio is processed in memory and not kept.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                accurate = gr.Checkbox(label="Accurate mode (N-best + LLM rescoring, slower)", value=False)
                with gr.Accordion("Advanced", open=False):
                    prompt = gr.Textbox(label="Descriptive prompt (leave empty for none)",
                                        value=get_default_prompt(), lines=3, placeholder=PROMPT_1)
                    beams = gr.Slider(1, 8, value=1 if default_device() == "cpu" else 5, step=1,
                                      label="Beam size (higher = more accurate, slower; 1 on CPU-only machines)")
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                text = _textbox(label="Transcript", lines=10)
                info = gr.Markdown()
                srt = gr.File(label="Subtitles (.srt)")
        table = gr.Dataframe(headers=["start", "end", "text"], label="Segments", wrap=True)
        btn.click(transcribe, [audio, accurate, prompt, beams], [text, table, srt, info])
    return demo


def get_default_prompt() -> str:
    """The prompt the model was trained with (clear_config.json); empty for models trained without one."""
    from .config import ModelConfig

    return ModelConfig.load(MODEL).prompt or ""


def main():
    build_demo().queue(max_size=16, default_concurrency_limit=1).launch()


if __name__ == "__main__":
    main()
