from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .base import Backend
from ..config import SAMPLE_RATE
from ..textnorm import text_to_phoneme_ids
from ..voices import load_voice


def _require_ort():
    try:
        import onnxruntime as ort  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "onnxruntime is required for the ONNX backend. Install with `pip install chotu-tts[onnx]`."
        ) from e
    return ort


class OnnxBackend(Backend):
    """ONNX Runtime backend for Chotu-TTS v0.3 (streaming-chunked inference)."""

    def __init__(
        self,
        model_path: str | Path,
        vocab_path: str | Path,
        sample_rate: int = SAMPLE_RATE,
        providers: list[str] | None = None,
        chunk_size: int = 8,
        lookahead: int = 8,
    ):
        ort = _require_ort()
        self.model_path = str(model_path)
        self.vocab_path = Path(vocab_path)
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.lookahead = lookahead
        self.sess = ort.InferenceSession(self.model_path, providers=providers or ["CPUExecutionProvider"])
        self._input_meta = list(self.sess.get_inputs())
        self._state_names = [
            inp.name for inp in self._input_meta if inp.name not in {"phoneme_chunk", "voice_vec", "commit_len"}
        ]

    def _init_states(self) -> dict[str, np.ndarray]:
        states: dict[str, np.ndarray] = {}
        for inp in self._input_meta:
            if inp.name in {"phoneme_chunk", "voice_vec", "commit_len"}:
                continue
            shape = [d if isinstance(d, int) else 1 for d in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            states[inp.name] = np.zeros(shape, dtype=dtype)
        return states

    def _synth_ids(self, ids: list[int], voice_vec: np.ndarray) -> Iterator[np.ndarray]:
        states = self._init_states()
        pos = 0
        while pos < len(ids):
            commit = min(self.chunk_size, len(ids) - pos)
            window = ids[pos : min(len(ids), pos + commit + self.lookahead)]
            chunk_ids = np.array([window], dtype=np.int64)
            out = self.sess.run(
                None,
                {
                    "phoneme_chunk": chunk_ids,
                    "voice_vec": voice_vec,
                    "commit_len": np.array([commit], dtype=np.int64),
                    **states,
                },
            )
            audio = np.asarray(out[0]).reshape(-1).astype(np.float32)
            states = dict(zip(self._state_names, out[1:]))
            pos += commit
            if audio.size:
                yield audio

    def synthesize(self, text: str, voice: str, **kwargs) -> np.ndarray:
        voice_path = kwargs.get("voice_path")
        if not voice_path:
            raise ValueError("voice_path is required for OnnxBackend.synthesize")
        ids = text_to_phoneme_ids(text, self.vocab_path, voice)
        voice_vec = load_voice(voice_path, dim=224)
        chunks = list(self._synth_ids(ids, voice_vec))
        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)

    def stream(self, text: str, voice: str, **kwargs) -> Iterable[np.ndarray]:
        voice_path = kwargs.get("voice_path")
        if not voice_path:
            raise ValueError("voice_path is required for OnnxBackend.stream")
        ids = text_to_phoneme_ids(text, self.vocab_path, voice)
        voice_vec = load_voice(voice_path, dim=224)
        yield from self._synth_ids(ids, voice_vec)
