from __future__ import annotations

import pytest

from chotu_tts.cli._cli import main


@pytest.mark.integration
def test_onnx_synth_and_stream(tmp_path, hf_assets):
    pytest.importorskip("onnxruntime")

    synth_out = tmp_path / "synth.wav"
    stream_out = tmp_path / "stream.wav"

    assert main(["synth", "Hello integration test.", "--backend", "onnx", "--out", str(synth_out)]) == 0
    assert main(["stream", "Hello integration test.", "--backend", "onnx", "--out", str(stream_out)]) == 0

    assert synth_out.stat().st_size > 1000
    assert stream_out.stat().st_size > 1000


@pytest.mark.integration
def test_all_voices_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    from chotu_tts.cli.config import VOICES

    for voice in VOICES:
        out = tmp_path / f"{voice}.wav"
        assert main(["synth", "Voice check.", "--backend", "onnx", "--voice", voice, "--out", str(out)]) == 0
        assert out.stat().st_size > 1000, voice


@pytest.mark.integration
def test_onnx_pt_duration_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("torch")
    import wave

    text = "Parity between onnx and torch backends."
    a = tmp_path / "onnx.wav"
    b = tmp_path / "pt.wav"
    assert main(["synth", text, "--backend", "onnx", "--out", str(a)]) == 0
    assert main(["synth", text, "--backend", "pt", "--out", str(b)]) == 0

    def duration(p):
        with wave.open(str(p), "rb") as w:
            return w.getnframes() / w.getframerate()

    da, db = duration(a), duration(b)
    assert abs(da - db) / max(da, db) < 0.25
