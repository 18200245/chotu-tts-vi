from __future__ import annotations

import pytest

from chotu_tts.cli import _build_parser, main


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        _build_parser().parse_args([])


def test_voices_command(capsys):
    assert main(["voices"]) == 0
    out = capsys.readouterr().out
    assert "af_bella (default)" in out


def test_models_command(capsys):
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "int8_mm" in out
    assert "chotu_tts_v0_3.pt" in out


def test_synth_defaults(capsys):
    args = _build_parser().parse_args(["synth", "hello"])
    assert args.voice == "af_bella"
    assert args.backend == "auto"
    assert args.model_version == "v0.3"
