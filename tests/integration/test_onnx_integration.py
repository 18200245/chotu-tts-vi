from __future__ import annotations

import pytest

from cli._cli import main


@pytest.mark.integration
def test_onnx_synth_and_stream(tmp_path, hf_assets):
    pytest.importorskip("onnxruntime")

    synth_out = tmp_path / "synth.wav"
    stream_out = tmp_path / "stream.wav"

    assert main(["synth", "Hello integration test.", "--backend", "onnx", "--out", str(synth_out)]) == 0
    assert main(["stream", "Hello integration test.", "--backend", "onnx", "--out", str(stream_out)]) == 0

    assert synth_out.stat().st_size > 1000
    assert stream_out.stat().st_size > 1000
