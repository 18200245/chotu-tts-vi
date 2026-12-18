from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainConfig:
    manifest: Path
    out_dir: Path
    steps: int = 1000
    batch_size: int = 2
    crop_frames: int = 96
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    save_every: int = 100
    log_every: int = 10
    val_every: int = 100
    val_fraction: float = 0.05
    device: str = "cpu"
    seed: int = 0
    resume: Path | None = None
    model_cfg: dict[str, Any] = field(default_factory=dict)
    stage: int = 3
    dur_loss: str = "mse"

    # Loss weights
    w_dur: float = 1.0
    w_mcep: float = 1.5
    w_lf0: float = 1.0
    w_energy: float = 1.0
    w_bap: float = 0.5
    w_voi: float = 0.5
    w_latent: float = 0.1
