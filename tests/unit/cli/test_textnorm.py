from __future__ import annotations

import pytest

from chotu_tts.cli.textnorm import is_british_voice, text_to_phoneme_ids


@pytest.mark.parametrize(
    ("voice", "expected"),
    [("bf_emma", True), ("bm_lewis", True), ("af_bella", False), ("am_adam", False)],
)
def test_british_voice_detection(voice, expected):
    assert is_british_voice(voice) is expected


def test_empty_text_raises(hf_assets):
    with pytest.raises(ValueError):
        text_to_phoneme_ids("   ", hf_assets["vocab"], "af_bella")


def test_ids_bos_eos_and_vocab(hf_assets):
    ids = text_to_phoneme_ids("Hello world.", hf_assets["vocab"], "af_bella")
    assert len(ids) > 2
    assert ids[0] == 0
    assert ids[-1] == 0
    assert all(isinstance(i, int) for i in ids)


def test_british_variant_differs(hf_assets):
    us = text_to_phoneme_ids("schedule tomato", hf_assets["vocab"], "af_bella")
    gb = text_to_phoneme_ids("schedule tomato", hf_assets["vocab"], "bf_emma")
    assert us != gb
