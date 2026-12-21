---
title: CLEAR Hindi-English ASR
emoji: 🎙️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# CLEAR: Hindi-English code-switched speech recognition

**Try it in your browser (free, nothing to install):** [abhinav73888.github.io/clear-hinglish-code-mixed-asr](https://abhinav73888.github.io/clear-hinglish-code-mixed-asr/).
The fully fine-tuned model runs client-side with transformers.js (8-bit ONNX,
[Abhi2129/whisper-small-hinglish-mucs-onnx](https://huggingface.co/Abhi2129/whisper-small-hinglish-mucs-onnx));
a CTranslate2 build for faster-whisper and the server is at
[Abhi2129/whisper-small-hinglish-mucs-ct2](https://huggingface.co/Abhi2129/whisper-small-hinglish-mucs-ct2).
The browser page (`docs/`) splits audio at pauses into chunks of at most 20 s, like `clear_asr/segment.py`; on the
sample lecture in `docs/demo/` it scores T-WER 28.8.

A replication of *CLEAR: Code-Mixed ASR with LLM-Driven Rescoring* on the MUCS 2021 Hindi-English
dataset, packaged so it can be trained, evaluated and deployed.

* **Acoustic model**: Whisper-small fine-tuned on MUCS with a frozen encoder and a descriptive prompt.
* **Rescoring ("accurate mode")**: beam-search N-best list, each candidate scored as
  `Whisper log-prob + λ · LLM log-prob + γ · words`, with λ and γ tuned on a dev set.
* **Metrics**: S-WER (strict), P-WER (punctuation-insensitive), T-WER (Latin and Devanagari spellings of the
  same word count as equal).
* **App**: a web app (upload or record → live transcript, waveform player synced to the text, inline
  corrections, TXT/SRT/VTT/JSON export, history), installable as a desktop or phone app; plus a REST API, a CLI,
  Docker and Hugging Face Spaces.

> The YAML block at the top of this file configures the Hugging Face Space; GitHub shows it as a table.

## Results

MUCS 2021 Hindi-English test set, all 3,136 segments (37,611 reference words). Kaggle runs 3 and 4; the raw tables
and logs are in `kaggle_run3/` and `kaggle_run4/`.

| System | S-WER | P-WER | T-WER |
|---|---|---|---|
| Whisper-small zero-shot (no language tag) | 143.59 | 139.47 | 133.73 |
| PromptingWhisper (large-v2, `hi` tag) | 67.57 | 62.74 | 53.74 |
| Whisper FE (frozen encoder) | 40.32 | 39.34 | 34.64 |
| Whisper FE + prompt | 40.78 | 39.49 | 34.72 |
| CLEAR (FE + prompt + N-best rescoring) | 40.03 | 38.90 | 34.10 |
| Whisper FT (full fine-tune) | 37.25 | 36.23 | 31.00 |
| **CLEAR (FT + N-best rescoring)** | **36.67** | **35.80** | **30.61** |

**Finding.** With Qwen2.5-0.5B as the rescoring LM, tuning on the dev set set the LM weight λ and the word bonus γ to 0:
the "CLEAR" and "LM only" rows are identical, so the small gain over plain decoding comes from beam search, not from
the LLM. A larger LM or a finer λ grid is the next thing to try. In run 3 PromptingWhisper produced empty output for
every segment (100% WER); run 4 fixed this.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
clear-server --open                             # the app, at http://127.0.0.1:7860
clear-transcribe talk.mp3 --model <model> --srt talk.srt
```

On a Mac you can also double-click `scripts/CLEAR.command` in Finder: it creates the environment on first run,
starts the server and opens the app.

Without a fine-tuned model the app uses `openai/whisper-small`, which is **not** trained on code-mixed speech.
Point it to your model with `CLEAR_MODEL=<hub id or folder> clear-server --open` (or `--model <...>`).

## The app

1. **Add audio**: drop a file anywhere on the page, browse for one, or press the red button to record.
   The browser converts the audio to 16 kHz mono before upload, so even a large video sends only a few MB.
   Formats the browser cannot decode are sent as they are and converted on the server with ffmpeg.
2. **Pick a mode**: *Fast* (default) or *Accurate* (N-best + LLM rescoring; slower, needs the transformers
   back-end). *Advanced* holds the beam size and the context prompt, pre-filled from the model's `clear_config.json`.
3. **Transcribe** (or ⌘/Ctrl + Enter). Segments appear as they are decoded; you can cancel at any time.
4. **Review**: the waveform player highlights the segment being spoken. Click a timestamp or the waveform to
   jump, Space to play or pause, and click any text to correct it. Copy, or download TXT, SRT, VTT or JSON.
5. **History** (left sidebar) keeps every transcript, with your corrections, in this browser's local storage.
   Audio is never stored: the server deletes the upload as soon as it is decoded and drops the samples when the
   job ends.

**Install it as an app**: in Chrome or Edge, click the install icon at the right of the address bar
(on a phone: *Add to Home screen*). It then opens in its own window like a native app.

**Microphone**: browsers allow recording only on `localhost` or HTTPS. When serving to other machines
(`--host 0.0.0.0`), put it behind HTTPS (a Hugging Face Space already is) or use file upload.

### REST API

Interactive docs at `/api/docs`.

```bash
curl -F file=@talk.mp3 -F accurate=false http://127.0.0.1:7860/api/transcriptions   # → {"id": "...", ...}
curl http://127.0.0.1:7860/api/transcriptions/<id>          # status, progress, segments, result
curl http://127.0.0.1:7860/api/transcriptions/<id>/srt      # txt | srt | vtt | json
curl -X DELETE http://127.0.0.1:7860/api/transcriptions/<id>  # cancel
```

One model is shared by all users and jobs run one at a time on a worker thread (up to 16 waiting); the
server keeps the 50 most recent results in memory. The older Gradio demo is still available as `clear-app`.

## Workflow

### 1. Train (GPU, e.g. Colab)
Open [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb), or run the commands directly:

```bash
clear-train --data-root /content --out models/whisper_small_ft
clear-train --data-root /content --out models/whisper_small_fe --freeze-encoder
clear-train --data-root /content --out models/whisper_small_fe_prompt --freeze-encoder --prompt
```
Each run holds out 3 % of training *recordings* as a dev set, keeps the best checkpoint by dev loss, resumes
after a disconnect, and writes `clear_config.json` (language, prompt) next to the weights so serving decodes
the model exactly as it was trained.

### 2. Evaluate
```bash
clear-eval --data-root /content --model openai/whisper-small --name "Whisper ZS" --language none
clear-eval --data-root /content --model models/whisper_small_fe_prompt --name "Whisper FE + prompt"
clear-eval --data-root /content --model models/whisper_small_fe_prompt --name CLEAR --rescore --tune --save-weights
```
`results/<name>.csv` holds every utterance (`utt_id, ref, hyp`) and `results/results.json` the scores.
`--tune --save-weights` stores the tuned λ and γ in the model's `clear_config.json`; the app then uses them.

### 3. Speed up for serving (optional)
```bash
scripts/convert_ct2.sh models/whisper_small_fe_prompt        # → models/whisper_small_fe_prompt-ct2
CLEAR_MODEL=models/whisper_small_fe_prompt-ct2 clear-server   # faster-whisper back-end, ~4x faster
```
The faster-whisper back-end has no N-best output, so accurate mode is only available with the transformers
back-end.

### 4. Publish the model
```bash
hf auth login
scripts/push_to_hub.sh models/whisper_small_fe_prompt <user>/whisper-small-mucs-fe-prompt --private
```
Fill in [`MODEL_CARD.md`](MODEL_CARD.md) first. **Check the MUCS 2021 licence terms before making a model
trained on it public.**

### 5. Deploy

**Hugging Face Spaces (simplest).** Create a *Docker* Space and push this repository to it. The Space reads the
header of this README and builds the `Dockerfile`, which serves the app on port 7860. In the
Space settings set the variable `CLEAR_MODEL=<user>/<model>`, plus `HF_TOKEN` as a secret if the model is
private. CPU hardware works with the `-ct2` model; use a GPU Space for accurate mode.

**Docker.**
```bash
docker build -t clear-asr .
docker run -p 7860:7860 -e CLEAR_MODEL=<user>/<model> -v clear-cache:/data clear-asr
```
For a GPU host, change the base image as described at the top of the `Dockerfile` and run with `--gpus all`.

## Speed

Measured for a 5 s clip with whisper-small on the development Mac (4 CPU threads):

| Back-end / device | Beams | Time |
|---|---|---|
| transformers, CPU | 1 | 7 s |
| transformers, CPU | 5 | 25 s |
| faster-whisper int8, CPU | 5 | 18 s |
| transformers, Apple GPU (MPS) | 1 | 2.5 s |
| transformers, Apple GPU (MPS) | 5 | 5.6 s |

A CUDA GPU (Colab T4, a GPU Space) is much faster again. On CPU-only hosts the app defaults to beam size 1;
accurate mode (N-best + LLM) multiplies the cost and really needs a GPU. The device is picked automatically
(CUDA, then MPS, then CPU) and can be forced with `CLEAR_DEVICE`.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `CLEAR_MODEL` | `openai/whisper-small` | Hub id or local folder; a folder ending in `-ct2` uses faster-whisper |
| `CLEAR_BACKEND` | `auto` | `transformers` or `faster-whisper` |
| `CLEAR_LM` | from `clear_config.json`, else `Qwen/Qwen2.5-0.5B` | LLM for accurate mode |
| `CLEAR_MAX_AUDIO_S` | `600` | longest accepted audio, in seconds |
| `CLEAR_MAX_UPLOAD_MB` | `200` | largest accepted upload |
| `CLEAR_PRELOAD` | `1` | load the model when the server starts (`0`: on the first request) |
| `CLEAR_HOST`, `CLEAR_PORT` | `127.0.0.1`, `7860` | where `clear-server` listens (`PORT` also works) |
| `CLEAR_DEVICE` | `cuda`, else `mps`, else `cpu` | force a device |

## Layout
```
clear_asr/
  audio.py      any-format loading (soundfile, ffmpeg fallback), segment windows, resampling
  segment.py    VAD segmentation (Silero, energy fallback), chunks at most 20 s long
  model.py      WhisperASR (transformers: prompt, N-best, acoustic scores), FasterWhisperASR
  rescoring.py  LLM scorer, N-best scoring, λ/γ tuning
  pipeline.py   Transcriber: file → segments → text / .srt / JSON
  metrics.py    S-WER, P-WER, T-WER
  data.py       MUCS (Kaldi-style) loader, dev split by recording
  train.py      clear-train
  evaluate.py   clear-eval
  server.py     clear-server: REST API, job queue, serves web/
  web/          the app: index.html, app.js, style.css (no build step), PWA manifest, service worker
  app.py        older Gradio demo (clear-app)
  cli.py        clear-transcribe
tests/          pytest (fast by default; `pytest -m slow` loads real models)
scripts/        convert_ct2.sh, push_to_hub.sh, CLEAR.command (macOS launcher)
notebooks/      train_on_colab.ipynb
```

## Tests
```bash
pytest              # fast tests: metrics, audio, VAD, label layout, pipeline, API, app (about 20 s)
pytest -m slow      # real whisper-small, GPT-2 rescoring, faster-whisper conversion
CLEAR_GOLDEN_DIR=golden/ CLEAR_MODEL=<model> pytest -m slow -k golden   # regression gate on your own clips
```

## Limitations
* Trained on spoken technical tutorials: expect higher error rates on conversational or noisy speech.
* PromptingWhisper's `<|hi|><|en|>` tag concatenation is not reproduced; TDNN and E2E baselines are not included.
* T-WER uses a rule-based phonetic key, an approximation of transliteration-aware WER.
* Uploaded audio is processed in memory and dropped after each job; history lives only in the user's browser.
* Jobs run one at a time on a single model: fine for a demo or a small team, not for heavy traffic.
