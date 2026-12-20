from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chotu_tts.inference.torch import TorchBackend
from chotu_tts.cli.hub import get_pt_model_path


@pytest.fixture(scope="module")
def backend() -> TorchBackend:
    return TorchBackend(model_path=str(get_pt_model_path()), device="cpu", sample_rate=24000)


@pytest.mark.integration
def test_checkpoint_loads_without_missing_or_unexpected_keys(backend: TorchBackend) -> None:
    ckpt = torch.load(str(get_pt_model_path()), map_location="cpu", weights_only=False)

    for module, state_key in (
        (backend.predictor, "pred_state_dict"),
        (backend.vocoder, "vocoder_state_dict"),
    ):
        model_sd = module.state_dict()
        ckpt_sd = ckpt[state_key]
        missing = sorted(set(model_sd) - set(ckpt_sd))
        unexpected = sorted(set(ckpt_sd) - set(model_sd))
        assert not missing, f"missing in checkpoint: {missing}"
        assert not unexpected, f"unexpected in checkpoint: {unexpected}"
        for key, value in ckpt_sd.items():
            assert model_sd[key].shape == value.shape, f"shape mismatch for {key}"


@pytest.mark.integration
def test_synthesize_returns_audio(backend: TorchBackend, hf_assets) -> None:
    wav = backend.synthesize("Hello world.", "af_bella", voice_path=str(hf_assets["voice"]))

    assert isinstance(wav, np.ndarray)
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert wav.size > 0.5 * backend.sample_rate
    assert np.all(np.isfinite(wav))
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    assert rms > 0.005, f"waveform is too quiet: rms={rms}"


@pytest.mark.integration
def test_stream_yields_chunks(backend: TorchBackend, hf_assets) -> None:
    chunks = list(backend.stream("Hello world.", "af_bella", voice_path=str(hf_assets["voice"])))

    assert chunks, "stream produced no audio chunks"
    for chunk in chunks:
        assert isinstance(chunk, np.ndarray)
        assert chunk.ndim == 1
        assert np.all(np.isfinite(chunk))
    total = int(sum(c.size for c in chunks))
    assert total > 0
