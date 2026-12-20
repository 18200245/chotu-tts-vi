from __future__ import annotations

import numpy as np
import pytest


def _has_network() -> bool:
    try:
        import urllib.request

        urllib.request.urlopen("https://huggingface.co", timeout=5).close()
        return True
    except Exception:
        return False


HAS_NETWORK = _has_network()


@pytest.fixture(scope="session")
def hf_assets():
    """Download (cached) vocab + voice from HF once for the test session."""
    if not HAS_NETWORK:
        pytest.skip("network unavailable")
    from chotu_tts.cli.hub import get_vocab_path, get_voice_path

    return {"vocab": get_vocab_path(), "voice": get_voice_path("af_bella")}


@pytest.fixture()
def fake_wav():
    return (np.sin(np.linspace(0, 2 * np.pi * 440, 2400)) * 0.1).astype(np.float32)
