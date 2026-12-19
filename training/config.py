from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def lr_scale(
    step: int,
    steps: int,
    warmup_steps: int = 0,
    min_ratio: float = 0.1,
    schedule: str = "cosine",
) -> float:
    """LR multiplier for cosine decay with optional linear warmup."""
    if schedule != "cosine":
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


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
    stage1_scope: str = "encoder"
    dur_loss: str = "mse"
    lr_schedule: str = "cosine"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    max_minutes: float = 0.0

    # Loss weights
    w_dur: float = 1.0
    w_mcep: float = 1.5
    w_lf0: float = 1.0
    w_energy: float = 1.0
    w_bap: float = 0.5
    w_voi: float = 0.5
    w_latent: float = 0.1
