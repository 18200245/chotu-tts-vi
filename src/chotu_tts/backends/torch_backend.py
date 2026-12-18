from __future__ import annotations

from typing import Iterable
import numpy as np
from .base import Backend


class TorchBackend(Backend):
    """PyTorch backend for Chotu-TTS v0.3. TODO: implement clean minimal loader."""

    def __init__(self, model_path: str, device: str = "cpu", sample_rate: int = 24000):
        self.model_path = model_path
        self.device = device
        self.sample_rate = sample_rate
        raise NotImplementedError(
            "PyTorch backend is not implemented yet. Use --backend onnx for now (recommended)."
        )

    def synthesize(self, text: str, voice: str, **kwargs) -> np.ndarray:
        raise NotImplementedError

    def stream(self, text: str, voice: str, **kwargs) -> Iterable[np.ndarray]:
        raise NotImplementedError
