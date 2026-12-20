from __future__ import annotations

import numpy as np
import pytest

from chotu_tts.cli.config import ONNX_FILES
from chotu_tts.cli.hub import resolve_onnx_name, resolve_voice_file
from chotu_tts.cli.voices import blend_voices, load_voice


def test_resolve_onnx_name():
    for key, filename in ONNX_FILES.items():
        assert resolve_onnx_name(key) == filename
    assert resolve_onnx_name("custom.onnx") == "custom.onnx"
    with pytest.raises(ValueError):
        resolve_onnx_name("nope")


def test_resolve_voice_file():
    assert resolve_voice_file("af_bella") == "voices/af_bella.bin"
    assert resolve_voice_file("af_bella.bin") == "voices/af_bella.bin"


def test_fetch_file_mocked(tmp_path, monkeypatch):
    import chotu_tts.cli.hub as hub

    calls = {}

    def fake_download(repo_id, filename, revision=None):
        calls.update(repo_id=repo_id, filename=filename, revision=revision)
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", fake_download)
    out = hub.fetch_file("voices/af_bella.bin", repo_id="some/repo")
    assert out.name == "af_bella.bin"
    assert calls == {"repo_id": "some/repo", "filename": "voices/af_bella.bin", "revision": None}


def test_load_voice_wrong_size_raises(tmp_path):
    p = tmp_path / "bad.bin"
    np.zeros(10, dtype=np.float32).tofile(p)
    with pytest.raises(ValueError, match="expected 224"):
        load_voice(p, dim=224)


def test_blend_voices(tmp_path):
    dim = 224
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    np.ones(dim, dtype=np.float32).tofile(a)
    (np.ones(dim, dtype=np.float32) * 3).tofile(b)

    mixed = blend_voices([a, b])
    assert mixed.shape == (1, dim)
    np.testing.assert_allclose(mixed.reshape(-1), np.full(dim, 2.0), rtol=1e-6)

    weighted = blend_voices([a, b], weights=[0.75, 0.25])
    np.testing.assert_allclose(weighted.reshape(-1), np.full(dim, 1.5), rtol=1e-6)

    with pytest.raises(ValueError):
        blend_voices([a, b], weights=[1.0])
