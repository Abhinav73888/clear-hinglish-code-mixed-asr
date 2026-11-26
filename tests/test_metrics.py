import pytest

from clear_asr.metrics import CodeMixWER

M = CodeMixWER()


def test_devanagari_marks_survive():
    assert M.strict_norm("स्वागत है") == ["स्वागत", "है"]
    assert M.punct_norm("स्वागत है।") == ["स्वागत", "है"]


@pytest.mark.parametrize("dev,lat", [
    ("ट्यूटोरियल", "tutorial"), ("क्लिक", "click"), ("पासवर्ड", "password"), ("एंटर", "enter"),
    ("कंप्यूटर", "computer"), ("वीडियो", "video"), ("ऑप्शन", "option"), ("फ़ाइल", "file"),
    ("टाइप", "type"), ("सॉफ्टवेयर", "software"), ("डॉक्यूमेंट", "document"),
])
def test_cross_script_keys_match(dev, lat):
    assert M.phonetic_key(dev) == M.phonetic_key(lat)


def test_metric_ordering():
    r = M.compute_all(["इस tutorial में आपका स्वागत है"], ["इस ट्यूटोरियल में आपका स्वागत है।"])
    assert r["S-WER"] > r["P-WER"] > r["T-WER"] == 0.0


def test_same_script_must_match_exactly():
    assert M.compute_all(["में"], ["मैं"])["T-WER"] == 100.0
    assert M.compute_all(["का"], ["की"])["T-WER"] == 100.0


def test_empty_hypothesis_counts_as_deletions():
    r = M.compute_all(["a b c"], [""])
    assert r["S-WER"] == 100.0 and r["empty_hyps"] == 1 and r["S/D/I (P-WER)"] == [0, 3, 0]


def test_spoken_symbols():
    assert M.compute_all(["file dot txt"], ["file.txt"])["P-WER"] == 0.0


def test_edit_counts():
    assert M.edits("a b c d".split(), "a x c d e".split()) == (1, 0, 1)
    assert M.edits([], ["a"]) == (0, 0, 1)
