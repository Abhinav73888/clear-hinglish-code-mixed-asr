"""Label layout of the training data (needs the whisper-small tokenizer; downloads ~3 MB once)."""
from pathlib import Path

import pytest

from clear_asr.config import PROMPT_1
from clear_asr.train import WhisperCollator, WhisperTrainSet

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def proc():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.WhisperProcessor.from_pretrained("openai/whisper-small")
    except Exception as e:  # offline without cache
        pytest.skip(f"whisper tokenizer unavailable: {e}")


def _sample(text, dur=3.0):
    return dict(utt_id="u", wav_id="w", audio_path=str(DATA / "tutorial_hi_en.wav"), start=0.0, end=dur,
                dur=dur, transcript=text)


@pytest.mark.parametrize("prompt", [None, PROMPT_1])
def test_labels_learn_eot_and_mask_prompt(proc, prompt):
    tok = proc.tokenizer
    ds = WhisperTrainSet([_sample("इस tutorial में आपका स्वागत है")], proc, prompt, verbose=False)
    item = ds[0]
    dec, lab = item["decoder_input_ids"], item["labels"]
    assert len(dec) == len(lab) and item["input_features"].shape == (80, 3000)
    n_prompt = len(ds.prompt)
    assert tok.convert_ids_to_tokens(dec[n_prompt]) == "<|startoftranscript|>"
    assert lab[:n_prompt] == [-100] * n_prompt
    assert tok.convert_ids_to_tokens(lab[n_prompt]) == "<|hi|>"           # first learned target
    assert tok.convert_ids_to_tokens(lab[-1]) == "<|endoftext|>"           # EOS is learned
    if prompt:
        assert tok.convert_ids_to_tokens(dec[0]) == "<|startofprev|>"


def test_collator_masks_only_padding(proc):
    eot = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    ds = WhisperTrainSet([_sample("short"), _sample("a much longer transcript with many more words")], proc,
                         verbose=False)
    b = WhisperCollator(eot)([ds[0], ds[1]])
    short_len = len(ds[0]["labels"])
    assert b["labels"].shape == b["decoder_input_ids"].shape
    assert (b["labels"][0, short_len:] == -100).all()
    assert b["labels"][0, short_len - 1].item() == eot                   # EOS kept, padding masked
    assert (b["labels"] == eot).sum().item() == 2


def test_long_audio_and_long_labels_are_dropped(proc):
    ds = WhisperTrainSet([_sample("ok", dur=31.0), _sample("word " * 500), _sample("fine")], proc, verbose=False)
    assert len(ds) == 1
