"""Chotu-TTS v0.3 predictor training entrypoint.

Usage:
    python training/train.py --manifest out/manifest.jsonl --out-dir runs/v03_s1 --steps 1000

Checkpoints are written to <out-dir>/checkpoints/*.pt and can be resumed with
--resume <ckpt>.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from models.v03 import ChotuV03Predictor
from training.config import TrainConfig
from training.dataset import build_batch, load_manifest
from training.losses import (
    delta_std_loss,
    duration_loss,
    masked_bce_logits,
    masked_l1,
    masked_mse,
)


def _split(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    if val_fraction <= 0 or len(rows) < 2:
        return rows, rows
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_val = max(1, int(len(rows) * val_fraction))
    val = [rows[i] for i in idx[:n_val]]
    train = [rows[i] for i in idx[n_val:]] or val
    return train, val


def _forward_loss(model: ChotuV03Predictor, batch: dict[str, torch.Tensor], cfg: TrainConfig):
    ids = batch["ids"]
    p_mask = batch["p_mask"]
    durs = batch["durs"]
    f_mask = batch["f_mask"]

    enc, log_dur = model.encode_phonemes(ids, batch["spk"], p_mask=p_mask)
    l_dur = duration_loss(log_dur, durs.long(), p_mask)

    # Batched phoneme -> frame expansion using precomputed p2f/pos.
    exp_enc = torch.gather(
        enc, 1, batch["p2f"].unsqueeze(-1).expand(-1, -1, enc.shape[-1])
    )
    dec_spk = model.get_dec_spk(batch["spk"])
    lf0_p, voi_p, mcep_p, bap_p, lat_p, e_p = model.decode_frames_voice(
        exp_enc, batch["pos"], dec_spk, f_mask=f_mask
    )

    l_mcep = masked_l1(mcep_p, batch["mcep"], f_mask)
    l_lf0 = delta_std_loss(lf0_p, batch["lf0"], f_mask * (batch["voi"] > 0.5).float())
    l_energy = delta_std_loss(e_p, batch["energy"], f_mask)
    l_bap = masked_bce_logits(bap_p, batch["bap"], f_mask)
    l_voi = masked_bce_logits(voi_p.clamp(1e-4, 1 - 1e-4).logit(), batch["voi"], f_mask)
    l_latent = masked_mse(lat_p, torch.zeros_like(lat_p), f_mask)

    total = (
        cfg.w_dur * l_dur
        + cfg.w_mcep * l_mcep
        + cfg.w_lf0 * l_lf0
        + cfg.w_energy * l_energy
        + cfg.w_bap * l_bap
        + cfg.w_voi * l_voi
        + cfg.w_latent * l_latent
    )
    parts = {
        "dur": float(l_dur.detach()),
        "mcep": float(l_mcep.detach()),
        "lf0": float(l_lf0.detach()),
        "energy": float(l_energy.detach()),
        "bap": float(l_bap.detach()),
        "voi": float(l_voi.detach()),
        "latent": float(l_latent.detach()),
    }
    return total, parts


def _save_ckpt(path: Path, model, opt, step: int, cfg: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_config": model.config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict() if opt else None,
            "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.3 predictor")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        manifest=Path(args.manifest),
        out_dir=Path(args.out_dir),
        steps=args.steps,
        batch_size=args.batch_size,
        crop_frames=args.crop_frames,
        lr=args.lr,
        save_every=args.save_every,
        log_every=args.log_every,
        val_every=args.val_every,
        val_fraction=args.val_fraction,
        device=args.device,
        seed=args.seed,
        resume=Path(args.resume) if args.resume else None,
    )

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rows = load_manifest(cfg.manifest)
    train_rows, val_rows = _split(rows, cfg.val_fraction, cfg.seed)

    model = ChotuV03Predictor(cfg.model_cfg).to(cfg.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    start_step = 0

    if cfg.resume is not None:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        if ck.get("optimizer_state_dict"):
            opt.load_state_dict(ck["optimizer_state_dict"])
        start_step = int(ck.get("step", 0))
        print(f"[resume] {cfg.resume} @ step {start_step}", flush=True)

    ckpt_dir = cfg.out_dir / "checkpoints"
    log_path = cfg.out_dir / "train_log.jsonl"
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for step in range(start_step, cfg.steps):
        batch_rows = [
            train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(cfg.batch_size)
        ]
        batch = build_batch(batch_rows, cfg.crop_frames, rng)
        loss, parts = _forward_loss(model, batch, cfg)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if (step + 1) % cfg.log_every == 0:
            el = time.perf_counter() - t0
            rec = {"step": step + 1, "loss": loss.detach().item(), "elapsed_s": round(el, 1), **parts}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step + 1:5d}] loss={rec['loss']:.4f} dur={parts['dur']:.4f} "
                f"mcep={parts['mcep']:.4f} lf0={parts['lf0']:.4f} e={parts['energy']:.4f}",
                flush=True,
            )

        if (step + 1) % cfg.save_every == 0 or (step + 1) == cfg.steps:
            path = ckpt_dir / f"v03_s1_step{step + 1}.pt"
            _save_ckpt(path, model, opt, step + 1, cfg)
            _save_ckpt(ckpt_dir / "v03_s1_latest.pt", model, opt, step + 1, cfg)
            print(f"[save] {path}", flush=True)

        if (step + 1) % cfg.val_every == 0:
            model.eval()
            with torch.inference_mode():
                vb = build_batch(val_rows, cfg.crop_frames, np.random.default_rng(0))
                v_loss, v_parts = _forward_loss(model, vb, cfg)
            model.train()
            print(f"[val {step + 1:5d}] loss={float(v_loss):.4f} {v_parts}", flush=True)

    print(
        f"[done] steps={cfg.steps} elapsed={time.perf_counter() - t0:.1f}s "
        f"out={cfg.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
