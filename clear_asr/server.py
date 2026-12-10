"""CLEAR web app: a REST API plus the browser front end in clear_asr/web.

    clear-server                      # http://127.0.0.1:7860
    clear-server --open               # ... and open it in the browser
    clear-server --host 0.0.0.0 --model you/whisper-small-mucs-fe-prompt

One model is loaded once and shared; jobs run one at a time on a worker thread, so a long file never
blocks the API. The browser polls a job for progress and partial segments.

API (all JSON unless noted):
    GET    /api/info                         model, device, whether accurate mode is available, limits
    POST   /api/transcriptions               multipart: file, accurate (bool), beams (int), prompt (str)
    GET    /api/transcriptions/{id}          status, progress, segments so far, result when done
    DELETE /api/transcriptions/{id}          cancel a queued or running job
    GET    /api/transcriptions/{id}/{fmt}    download as txt | srt | vtt | json
    GET    /api/health

Environment variables: CLEAR_MODEL, CLEAR_BACKEND, CLEAR_LM, CLEAR_DEVICE, CLEAR_MAX_AUDIO_S (default 600),
CLEAR_MAX_UPLOAD_MB (default 200), CLEAR_PRELOAD (default 1: load the model at start-up).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import tempfile
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .audio import AudioError, load_audio
from .config import PROMPT_1, SR, ModelConfig, default_device
from .pipeline import Transcript, Transcriber

log = logging.getLogger("clear_asr.server")
WEB_DIR = Path(__file__).parent / "web"
_UNSET = object()


class JobCancelled(Exception):
    pass


@dataclass
class Settings:
    model: str = field(default_factory=lambda: os.environ.get("CLEAR_MODEL", "openai/whisper-small"))
    backend: str = field(default_factory=lambda: os.environ.get("CLEAR_BACKEND", "auto"))
    lm: Optional[str] = field(default_factory=lambda: os.environ.get("CLEAR_LM") or None)
    max_audio_s: float = field(default_factory=lambda: float(os.environ.get("CLEAR_MAX_AUDIO_S", "600")))
    max_upload_mb: float = field(default_factory=lambda: float(os.environ.get("CLEAR_MAX_UPLOAD_MB", "200")))
    max_queue: int = 16
    keep_jobs: int = 50
    preload: bool = field(default_factory=lambda: os.environ.get("CLEAR_PRELOAD", "1") != "0")


@dataclass
class Job:
    id: str
    filename: str
    audio: Optional[np.ndarray]
    duration: float
    accurate: bool = False
    beams: Optional[int] = None
    prompt: object = _UNSET
    status: str = "queued"                 # queued | running | done | error | cancelled
    progress: float = 0.0
    message: str = "Waiting in the queue"
    segments: List[dict] = field(default_factory=list)
    result: Optional[Transcript] = None
    error: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    cancel: bool = False

    @property
    def finished(self) -> bool:
        return self.status in ("done", "error", "cancelled")

    def public(self, position: int = 0) -> dict:
        d = dict(id=self.id, filename=self.filename, duration=round(self.duration, 2), status=self.status,
                 progress=round(self.progress, 3), message=self.message, segments=self.segments,
                 error=self.error, notes=self.notes, accurate=self.accurate, queue_position=position)
        if self.result is not None:
            d["result"] = self.result.to_dict()
        return d


class Engine:
    """Owns the shared model and the worker thread that runs jobs one at a time."""

    def __init__(self, settings: Settings, factory: Optional[Callable[[], Transcriber]] = None):
        self.settings = settings
        self.factory = factory or (lambda: Transcriber(settings.model, backend=settings.backend, lm=settings.lm))
        self.cfg = ModelConfig.load(settings.model)
        self.transcriber: Optional[Transcriber] = None
        self.state, self.load_error = "not loaded", None
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self.queue: "queue.Queue[Job]" = queue.Queue()
        self._load_lock, self._jobs_lock = threading.Lock(), threading.Lock()
        threading.Thread(target=self._worker, name="clear-worker", daemon=True).start()

    # ---- model ---------------------------------------------------------------------------------------
    def get_transcriber(self) -> Transcriber:
        with self._load_lock:
            if self.transcriber is None:
                self.state = "loading"
                try:
                    self.transcriber = self.factory()
                except Exception as e:
                    self.state, self.load_error = "error", str(e)
                    raise
                self.state, self.load_error = "ready", None
            return self.transcriber

    def warm_up(self) -> None:
        def run():
            try:
                self.get_transcriber()
            except Exception:
                log.exception("model failed to load")
        threading.Thread(target=run, name="clear-warmup", daemon=True).start()

    def info(self) -> dict:
        t = self.transcriber
        device = getattr(getattr(t, "asr", None), "device", None) or default_device()
        can_rescore = t.can_rescore if t else not self.settings.model.rstrip("/").endswith("-ct2")
        return dict(
            version=__version__, model=self.settings.model, state=self.state, error=self.load_error,
            device=str(device), backend=type(t.asr).__name__ if t else self.settings.backend,
            accurate_available=can_rescore, accurate_tuned=bool(t.rescoring_is_tuned) if t else self.cfg.lm is not None,
            lm=(t.lm_name if t else None) or self.settings.lm or self.cfg.lm,
            default_prompt=self.cfg.prompt or "", prompt_placeholder=PROMPT_1,
            default_beams=1 if str(device) == "cpu" else 5,
            max_audio_s=self.settings.max_audio_s, max_upload_mb=self.settings.max_upload_mb,
            queue_length=sum(1 for j in self.jobs.values() if j.status == "queued"))

    # ---- jobs ----------------------------------------------------------------------------------------
    def submit(self, job: Job) -> Job:
        with self._jobs_lock:
            waiting = sum(1 for j in self.jobs.values() if not j.finished)
            if waiting >= self.settings.max_queue:
                raise HTTPException(503, "The server is busy; try again in a minute.")
            self.jobs[job.id] = job
            finished = [k for k, j in self.jobs.items() if j.finished]
            for k in finished[:max(0, len(finished) - self.settings.keep_jobs)]:
                del self.jobs[k]
        self.queue.put(job)
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such transcription (the server keeps only recent ones).")
        return job

    def position(self, job: Job) -> int:
        if job.status != "queued":
            return 0
        queued = [j for j in self.jobs.values() if j.status == "queued"]
        return queued.index(job) + 1 if job in queued else 0

    def cancel(self, job: Job) -> None:
        job.cancel = True
        if job.status == "queued":
            job.status, job.message, job.audio = "cancelled", "Cancelled", None

    def _worker(self) -> None:
        while True:
            job = self.queue.get()
            if job.cancel or job.finished:
                continue
            try:
                self._run(job)
            except Exception:                       # never let the worker die
                log.exception("job %s crashed", job.id)

    def _run(self, job: Job) -> None:
        def check():
            if job.cancel:
                raise JobCancelled()

        def progress(frac: float, msg: str):
            check()
            job.progress, job.message = frac, msg

        def on_segments(segs):
            check()
            job.segments = [asdict(s) for s in segs]

        job.status, job.message = "running", "Loading the speech model"
        try:
            t = self.get_transcriber()
            check()
            accurate = job.accurate
            if accurate and not t.can_rescore:
                job.notes.append("Accurate mode needs the transformers back-end; used fast mode instead.")
                accurate = False
            if accurate:
                if not t.rescoring_is_tuned:
                    job.notes.append("Rescoring weights are not tuned for this model; used defaults.")
                job.message = f"Loading the language model ({t.lm_name})"
                t.rescorer()
                check()
            kw = {} if job.prompt is _UNSET else dict(prompt=job.prompt)
            job.result = t.transcribe(job.audio, rescore=accurate, num_beams=job.beams, progress=progress,
                                      on_segments=on_segments, **kw)
            job.accurate = accurate
            job.segments = [asdict(s) for s in job.result.segments]
            job.status, job.progress, job.message = "done", 1.0, "Done"
        except JobCancelled:
            job.status, job.message = "cancelled", "Cancelled"
        except Exception as e:
            log.exception("job %s failed", job.id)
            job.status, job.error, job.message = "error", str(e) or type(e).__name__, "Failed"
        finally:
            job.audio = None                        # audio is never kept after the job


def export(t: Transcript, fmt: str) -> Response:
    if fmt == "txt":
        return PlainTextResponse(t.text + "\n")
    if fmt == "srt":
        return PlainTextResponse(t.to_srt(), media_type="application/x-subrip")
    if fmt == "vtt":
        return PlainTextResponse(t.to_vtt(), media_type="text/vtt")
    if fmt == "json":
        return JSONResponse(t.to_dict())
    raise HTTPException(404, "Format must be txt, srt, vtt or json.")


def create_app(settings: Optional[Settings] = None, factory: Optional[Callable[[], Transcriber]] = None) -> FastAPI:
    settings = settings or Settings()
    engine = Engine(settings, factory)

    @asynccontextmanager
    async def lifespan(_app):
        if settings.preload:
            engine.warm_up()
        yield

    app = FastAPI(title="CLEAR ASR", version=__version__, lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    app.state.engine = engine

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_state": engine.state}

    @app.get("/api/info")
    def info():
        return engine.info()

    @app.post("/api/transcriptions", status_code=202)
    async def create(file: UploadFile = File(...), accurate: bool = Form(False), beams: Optional[int] = Form(None),
                     prompt: Optional[str] = Form(None)):
        if beams is not None and not 1 <= beams <= 10:
            raise HTTPException(422, "beams must be between 1 and 10")
        suffix = Path(file.filename or "audio").suffix[:10] or ".bin"
        limit = int(settings.max_upload_mb * 1024 * 1024)
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            size = 0
            with tmp:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File is larger than {settings.max_upload_mb:.0f} MB.")
                    tmp.write(chunk)
            if size == 0:
                raise HTTPException(400, "The file is empty.")
            try:
                audio = await run_in_threadpool(load_audio, tmp.name)
            except AudioError as e:
                raise HTTPException(400, f"Could not read the audio: {e}")
        finally:
            os.unlink(tmp.name)                      # only the decoded samples are kept, in memory
        duration = len(audio) / SR
        if duration > settings.max_audio_s:
            raise HTTPException(413, f"Audio is {duration / 60:.1f} min long; the limit is "
                                     f"{settings.max_audio_s / 60:.0f} min.")
        job = Job(id=uuid.uuid4().hex[:12], filename=file.filename or "recording", audio=audio,
                  duration=duration, accurate=accurate, beams=beams,
                  prompt=_UNSET if prompt is None else (prompt.strip() or None))
        engine.submit(job)
        return job.public(engine.position(job))

    @app.get("/api/transcriptions/{job_id}")
    def status(job_id: str):
        job = engine.get(job_id)
        return job.public(engine.position(job))

    @app.delete("/api/transcriptions/{job_id}")
    def cancel(job_id: str):
        job = engine.get(job_id)
        engine.cancel(job)
        return job.public()

    @app.get("/api/transcriptions/{job_id}/{fmt}")
    def download(job_id: str, fmt: str):
        job = engine.get(job_id)
        if job.result is None:
            raise HTTPException(409, f"The transcription is {job.status}.")
        resp = export(job.result, fmt)
        stem = Path(job.filename).stem or "transcript"
        resp.headers["Content-Disposition"] = f'attachment; filename="{stem}.{fmt}"'
        return resp

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("CLEAR_HOST", "127.0.0.1"),
                   help="0.0.0.0 to accept other machines (microphone recording then needs HTTPS)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("CLEAR_PORT", "7860"))))
    p.add_argument("--model", default=None, help="HF Hub id or local folder (default: $CLEAR_MODEL)")
    p.add_argument("--open", action="store_true", help="open the app in the default browser")
    a = p.parse_args(argv)

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if a.model:
        settings.model = a.model
    app = create_app(settings)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}"
    print(f"CLEAR is starting at {url} (model {settings.model})")
    if a.open:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
