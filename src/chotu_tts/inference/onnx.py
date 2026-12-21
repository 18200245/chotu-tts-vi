from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .base import Backend
from chotu_tts.cli.config import SAMPLE_RATE
from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.cli.voices import load_voice

_FIXED_INPUTS = {"phoneme_chunk", "voice_vec", "commit_len"}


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
        chunk_size: int = 2,
        lookahead: int = 2,
        chunk_growth: int = 8,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if lookahead < 0:
            raise ValueError("lookahead must be >= 0")
        if chunk_growth < 0:
            raise ValueError("chunk_growth must be >= 0")

        ort = _require_ort()
        self.model_path = str(model_path)
        self.vocab_path = Path(vocab_path)
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.lookahead = lookahead
        self.chunk_growth = chunk_growth
        self.sess = ort.InferenceSession(self.model_path, providers=providers or ["CPUExecutionProvider"])
        self._input_meta = list(self.sess.get_inputs())
        self._output_names = [o.name for o in self.sess.get_outputs()]
        self._state_names = [inp.name for inp in self._input_meta if inp.name not in _FIXED_INPUTS]

        # Derive voice vector dim from the session metadata when static.
        self.voice_dim = 224
        for inp in self._input_meta:
            if inp.name == "voice_vec" and len(inp.shape) == 2 and isinstance(inp.shape[-1], int):
                self.voice_dim = int(inp.shape[-1])

    def _init_states(self) -> dict[str, np.ndarray]:
        states: dict[str, np.ndarray] = {}
        for inp in self._input_meta:
            if inp.name in _FIXED_INPUTS:
                continue
            shape = [d if isinstance(d, int) else 1 for d in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            states[inp.name] = np.zeros(shape, dtype=dtype)
        return states

    def _synth_ids(self, ids: list[int], voice_vec: np.ndarray) -> Iterator[np.ndarray]:
        states = self._init_states()
        pos = 0
        # Adaptive chunking: small first chunks for low TTFA, then grow by
        # chunk_growth each step for throughput. Starts per call, so repeated
        # synthesize() calls always begin fresh at self.chunk_size.
        chunk = self.chunk_size
        while pos < len(ids):
            commit = min(chunk, len(ids) - pos)
            if commit <= 0:  # defensive: never loop forever
                raise RuntimeError("Streaming chunker made no progress (commit == 0).")
            # Commit tokens + lookahead halo. The ONNX input axis C is dynamic,
            # so we pass the exact window (no padding: 0 is BOS/EOS in this vocab).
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
            # Map state outputs by name (robust to output reordering).
            new_states = dict(zip(self._output_names[1:], out[1:]))
            states = {k: new_states.get(f"new_{k}", v) for k, v in states.items()}
            pos += commit
            chunk += self.chunk_growth
            if audio.size:
                yield audio

    def _prepare(self, text: str, voice: str, kwargs: dict) -> tuple[list[int], np.ndarray]:
        voice_path = kwargs.get("voice_path")
        if not voice_path:
            raise ValueError("voice_path is required for ONNX inference.")
        ids = text_to_phoneme_ids(text, self.vocab_path, voice, lang=kwargs.get("lang"))
        voice_vec = load_voice(voice_path, dim=self.voice_dim)
        return ids, voice_vec

    def synthesize(self, text: str, voice: str, **kwargs) -> np.ndarray:
        ids, voice_vec = self._prepare(text, voice, kwargs)
        chunks = list(self._synth_ids(ids, voice_vec))
        if not chunks:
            raise RuntimeError("The model produced no audio for this input.")
        return np.concatenate(chunks).astype(np.float32)

    def stream(self, text: str, voice: str, **kwargs) -> Iterable[np.ndarray]:
        ids, voice_vec = self._prepare(text, voice, kwargs)
        yield from self._synth_ids(ids, voice_vec)
