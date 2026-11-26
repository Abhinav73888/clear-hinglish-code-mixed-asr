---
language: [hi, en]
license: mit          # check: must be compatible with the MUCS 2021 data terms
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: openai/whisper-small
tags: [whisper, code-switching, hindi, hinglish, asr]
---

# Whisper-small fine-tuned on MUCS 2021 Hindi-English (CLEAR)

**TODO before publishing: fill in every field marked TODO and remove this line.**

## Model
* Base: `openai/whisper-small`
* Training: TODO (FT / frozen encoder), TODO steps, lr TODO, effective batch TODO; see `train_config.json`
* Descriptive prompt: see `clear_config.json`. It is applied automatically by the `clear_asr` package.
* Rescoring: LLM TODO, λ = TODO, γ = TODO (`clear_config.json`)

## Data
MUCS 2021 Hindi-English code-switched subtask (spoken tutorials). Dev set: 3 % of training recordings.
Licence and terms of the data: TODO (link). Users must comply with them.

## Evaluation (MUCS test set, TODO segments)

| System | S-WER | P-WER | T-WER |
|---|---|---|---|
| this model, top beam | TODO | TODO | TODO |
| this model + LLM rescoring | TODO | TODO | TODO |

S-WER is strict. P-WER ignores punctuation and spelled-out symbols. T-WER also counts Latin and Devanagari
spellings of the same word as equal (rule-based phonetic key).

## Use
```python
from clear_asr import Transcriber
t = Transcriber("TODO/this-repo")
print(t.transcribe("audio.wav").text)          # add rescore=True for the accurate mode
```

## Limitations
Trained on technical tutorials read by Indian speakers, so performance drops on conversational, noisy or other
domains. The output mixes Devanagari and Latin script the way the MUCS transcripts do.
