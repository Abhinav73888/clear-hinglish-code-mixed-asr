---
title: CLEAR Hindi-English ASR
emoji: 🎙️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# CLEAR: Hindi-English code-switched speech recognition

A replication of *CLEAR: Code-Mixed ASR with LLM-Driven Rescoring* on the MUCS 2021 Hindi-English
dataset, packaged so it can be trained, evaluated and deployed.

* **Acoustic model**: Whisper-small fine-tuned on MUCS with a frozen encoder and a descriptive prompt.
* **Rescoring ("accurate mode")**: beam-search N-best list, each candidate scored as
  `Whisper log-prob + λ · LLM log-prob + γ · words`, with λ and γ tuned on a dev set.
* **Metrics**: S-WER (strict), P-WER (punctuation-insensitive), T-WER (Latin and Devanagari spellings of the
  same word count as equal).
* **Serving**: Gradio app (upload or record audio → transcript, timestamps, `.srt`), CLI, Docker, Hugging Face Spaces.

> The YAML block at the top of this file configures the Hugging Face Space; GitHub shows it as a table.

## Results

Fill in after training (`results/results.json`). MUCS test set, all segments:

| System | S-WER | P-WER | T-WER |
|---|---|---|---|
| Whisper ZS (no language tag) | | | |
| Whisper FT | | | |
| Whisper FE | | | |
| Whisper FE + prompt | | | |
| CLEAR (FE + prompt + rescoring) | | | |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
python app.py                                   # http://127.0.0.1:7860
clear-transcribe talk.mp3 --model <model> --srt talk.srt
```

Without a fine-tuned model the app uses `openai/whisper-small`, which is **not** trained on code-mixed speech.
Point it to your model with `CLEAR_MODEL=<hub id or folder> python app.py`.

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
CLEAR_MODEL=models/whisper_small_fe_prompt-ct2 python app.py  # faster-whisper back-end, ~4x faster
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

**Hugging Face Spaces (simplest).** Create a Gradio Space and push this repository to it. The Space reads the
header of this README, installs `requirements.txt` and `packages.txt` (ffmpeg), and runs `app.py`. In the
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
| `CLEAR_MAX_AUDIO_S` | `600` | longest accepted upload, in seconds |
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
  app.py        Gradio UI
  cli.py        clear-transcribe
tests/          pytest (fast by default; `pytest -m slow` loads real models)
scripts/        convert_ct2.sh, push_to_hub.sh
notebooks/      train_on_colab.ipynb
```

## Tests
```bash
pytest              # fast tests: metrics, audio, VAD, label layout, pipeline, app (about 20 s)
pytest -m slow      # real whisper-small, GPT-2 rescoring, faster-whisper conversion
CLEAR_GOLDEN_DIR=golden/ CLEAR_MODEL=<model> pytest -m slow -k golden   # regression gate on your own clips
```

## Limitations
* Trained on spoken technical tutorials: expect higher error rates on conversational or noisy speech.
* PromptingWhisper's `<|hi|><|en|>` tag concatenation is not reproduced; TDNN and E2E baselines are not included.
* T-WER uses a rule-based phonetic key, an approximation of transliteration-aware WER.
* Uploaded audio is processed in memory; Gradio's temporary copies are deleted after an hour.
