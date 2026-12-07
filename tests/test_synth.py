"""`synth` speaks each line as one take, and one take is at most `max_sec`.
A line that needs more speech than that is split at sentence ends first, so
nothing is cut off; a line that fits stays one take. A fake synthesizer
stands in for Svara, so these need no model."""
import json

import numpy as np
import pytest

from voiceclone.audio import TTS_SR
from voiceclone.svara.synth import GenParams, fits_one_take, split_long_lines, synthesize_to_dir
from voiceclone.text import split_sentences, syllables

SHORT = GenParams(max_sec=8.0)   # with min_sps 2: a take holds up to 13 syllables
PARAGRAPH = "ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ. ಹೇಗಿದ್ದೀರಿ? ಊಟ ಆಯ್ತಾ।"   # 8 + 4 + 4 syllables


class FakeSynth:
    def __init__(self):
        self.calls = []   # (text, seed) per generate call

    def reference(self, ref_wav):
        return [0] * 7 * 12

    def generate(self, text, ref_tokens, ref_text, seed=0, p=GenParams()):
        self.calls.append((text, seed))
        return np.zeros(TTS_SR, dtype=np.float32), 7 * 12


@pytest.mark.parametrize("text, sentences", [
    ("ನಮಸ್ಕಾರ. ಹೇಗಿದ್ದೀರಿ? ಬನ್ನಿ!", ["ನಮಸ್ಕಾರ.", "ಹೇಗಿದ್ದೀರಿ?", "ಬನ್ನಿ!"]),       # Latin marks
    ("ಊಟ ಆಯ್ತಾ। ಬನ್ನಿ ॥", ["ಊಟ ಆಯ್ತಾ।", "ಬನ್ನಿ ॥"]),                              # danda, double danda
    ("ಒಂದು।ಎರಡು", ["ಒಂದು।", "ಎರಡು"]),                                              # danda with no space
    ("नमस्ते। आप कैसे हैं?", ["नमस्ते।", "आप कैसे हैं?"]),                          # Devanagari danda
    ("Pi is 3.5 today... really?", ["Pi is 3.5 today...", "really?"]),              # number, row of dots
    ("ಬನ್ನಿ ಕುಳಿತುಕೊಳ್ಳಿ", ["ಬನ್ನಿ ಕುಳಿತುಕೊಳ್ಳಿ"]),                                 # no terminator: one piece
])
def test_split_sentences(text, sentences):
    assert split_sentences(text) == sentences


def test_paragraph_over_the_cap_becomes_one_take_per_sentence_each_under_it():
    assert not fits_one_take(PARAGRAPH, SHORT)
    takes = split_long_lines([PARAGRAPH], SHORT)
    assert takes == ["ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ.", "ಹೇಗಿದ್ದೀರಿ?", "ಊಟ ಆಯ್ತಾ।"]
    assert all(fits_one_take(t, SHORT) for t in takes)


def test_line_that_fits_stays_one_take_even_with_several_sentences():
    line = "ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ. ಹೇಗಿದ್ದೀರಿ?"   # 12 syllables
    assert split_long_lines([line, "ಬನ್ನಿ"], SHORT) == [line, "ಬನ್ನಿ"]


def test_default_cap_splits_a_long_paragraph():
    paragraph = " ".join([PARAGRAPH] * 3)
    assert syllables(paragraph) / GenParams().min_sps + 1.5 > GenParams().max_sec
    assert split_long_lines([paragraph], GenParams()) == split_sentences(paragraph)


def test_text_whose_length_cannot_be_estimated_is_left_alone():
    urdu = "آپ کیسے ہیں؟ " * 20   # translit reads no syllables, so there is no estimate to split on
    assert split_long_lines([urdu], SHORT) == [urdu]


def test_synth_writes_one_wav_and_log_row_per_sentence(tmp_path):
    synth = FakeSynth()
    out = synthesize_to_dir(synth, [PARAGRAPH, "ಬನ್ನಿ"], "ref.wav", None, tmp_path, seed=5, p=SHORT,
                            log=lambda *a: None)
    rows = json.loads((out / "log.json").read_text(encoding="utf-8"))
    texts = ["ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ.", "ಹೇಗಿದ್ದೀರಿ?", "ಊಟ ಆಯ್ತಾ।", "ಬನ್ನಿ"]
    assert [r["text"] for r in rows] == texts
    assert [r["file"] for r in rows] == [f"sample_{i:02d}.wav" for i in range(4)]
    assert sorted(p.name for p in out.glob("sample_*.wav")) == [r["file"] for r in rows]
    assert synth.calls == [(t, 5 + i) for i, t in enumerate(texts)]


def test_synth_of_one_short_sentence_is_unchanged(tmp_path):
    synth = FakeSynth()
    out = synthesize_to_dir(synth, ["ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ"], "ref.wav", None, tmp_path, log=lambda *a: None)
    rows = json.loads((out / "log.json").read_text(encoding="utf-8"))
    assert [(r["file"], r["text"]) for r in rows] == [("sample_00.wav", "ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ")]
    assert synth.calls == [("ನಮಸ್ಕಾರ ರೀ ಎಲ್ಲಾರೂ", 0)]
