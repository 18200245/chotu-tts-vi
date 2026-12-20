from __future__ import annotations

import pytest

from chotu_tts.cli._cli import _build_parser, _pick_backend, main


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
    assert args.log == "default"


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "chotu-tts" in out
    assert "v0.3" in out


def test_unknown_voice_errors():
    with pytest.raises(SystemExit) as exc:
        main(["synth", "hello", "--voice", "nope"])
    assert "Unknown voice" in str(exc.value)
    assert "af_bella" in str(exc.value)


@pytest.mark.parametrize("mode", ["quiet", "default", "verbose"])
def test_log_modes_available(mode):
    for cmd in ("synth", "stream"):
        args = _build_parser().parse_args([cmd, "hello", "--log", mode])
        assert args.log == mode


def test_invalid_log_mode_rejected():
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["synth", "hello", "--log", "nope"])


def test_auto_backend_prefers_onnx():
    pytest.importorskip("onnxruntime")
    assert _pick_backend("auto") == "onnx"
    assert _pick_backend("pt") == "pt"
    assert _pick_backend("onnx") == "onnx"


def test_config_consistency():
    from chotu_tts.cli.config import (
        DEFAULT_PT_FILE,
        DEFAULT_VOICE,
        ONNX_FILES,
        VERSION,
        VOICES,
    )

    assert DEFAULT_VOICE in VOICES
    assert len(set(VOICES)) == len(VOICES) == 8
    assert VERSION == "v0.3"
    assert DEFAULT_PT_FILE.endswith(".pt")
    assert set(ONNX_FILES) == {"fp32", "int8_mm", "int8_all"}
    assert all(v.endswith(".onnx") for v in ONNX_FILES.values())
    assert len(set(ONNX_FILES.values())) == 3


def test_package_metadata():
    import importlib.metadata

    import chotu_tts
    import chotu_tts.cli as cli

    assert cli.__version__ == chotu_tts.__version__
    eps = importlib.metadata.entry_points()
    console = [e for e in eps.select(group="console_scripts") if e.name == "chotu-tts"]
    assert console, "console script 'chotu-tts' not installed"
    assert console[0].value == "chotu_tts.cli:main"
