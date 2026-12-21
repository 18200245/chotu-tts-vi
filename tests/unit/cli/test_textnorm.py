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


@pytest.mark.parametrize(
    ("voice", "expected"),
    [
        ("vi_finetuned_voice_3", True),
        ("ngoc_huyen_new", True),
        ("diem_trinh", True),
        ("af_bella", False),
        ("bf_emma", False),
        ("voice_0", False),
    ],
)
def test_vietnamese_voice_detection(voice, expected):
    from chotu_tts.cli.textnorm import is_vietnamese_voice

    assert is_vietnamese_voice(voice) is expected


def test_load_vocab_from_kokoro_config_and_vi_g2p(tmp_path, monkeypatch):
    import json
    import chotu_tts.cli.textnorm as tn

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"vocab": {"s": 10, "i": 11, "n": 12, "→": 19}}), encoding="utf-8")
    assert tn.load_vocab(cfg) == {"s": 10, "i": 11, "n": 12, "→": 19}

    monkeypatch.setattr(tn, "_phonemize_vi", lambda text: "sin→")
    ids = tn.text_to_phoneme_ids("xin", cfg, "vi_finetuned_voice_3")
    assert ids == [0, 10, 11, 12, 19, 0]

    ids_explicit = tn.text_to_phoneme_ids("xin", cfg, "custom_spk", lang="vi")
    assert ids_explicit == [0, 10, 11, 12, 19, 0]
