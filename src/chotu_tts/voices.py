from __future__ import annotations

from pathlib import Path
import numpy as np


def load_voice(path: str | Path, dim: int = 224) -> np.ndarray:
    voice = np.fromfile(Path(path), dtype=np.float32).reshape(1, dim)
    return voice


def blend_voices(paths: list[str | Path], weights: list[float] | None = None, dim: int = 224) -> np.ndarray:
    if not paths:
        raise ValueError("At least one voice path is required.")
    if weights is None:
        weights = [1.0 / len(paths)] * len(paths)
    if len(weights) != len(paths):
        raise ValueError("weights length must match paths length.")
    vecs = [load_voice(p, dim=dim).reshape(-1) for p in paths]
    w = np.asarray(weights, dtype=np.float32)
    w = w / max(float(w.sum()), 1e-8)
    mixed = np.sum(np.stack(vecs, axis=0) * w[:, None], axis=0)
    return mixed.astype(np.float32).reshape(1, dim)
