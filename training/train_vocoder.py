"""Chotu-TTS v0.3 vocoder GAN training (HiFi-GAN style).

Trains the v0.3 vocoder to reconstruct waveform from acoustic features using:
  - reconstruction: multi-resolution STFT L1 + mel L1
  - adversarial: hinge GAN (MPD + MRD) with feature matching

Data comes from the same manifest contract as training/train.py (feat npz +
audio_path). The latent input is zeros in this standalone vocoder stage; joint
predictor+vocoder fine-tuning can come later.

Usage:
    python training/train_vocoder.py --manifest out/manifest.jsonl --out-dir runs/v03_voc
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.v03 import ChotuV03Vocoder
from training.dataset import HOP_80HZ, build_vocoder_batch, load_manifest
from training.discriminators import (
    CombinedDiscriminators,
    disc_hinge_loss,
    feature_matching_loss,
    gen_hinge_loss,
)

FS = 24000


def _mel_basis(n_mels: int = 80, n_fft: int = 1024, sr: int = FS) -> torch.Tensor:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (ce - lo + 1e-8), (hi - freqs) / (hi - ce + 1e-8)), 0, None)
    return torch.from_numpy(fb)


_MEL = _mel_basis()


def _mel_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mel = _MEL.to(pred.device)
    win = torch.hann_window(1024, device=pred.device)

    def _logmel(x: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(x, 1024, hop_length=256, win_length=1024, window=win, return_complex=True)
        power = (torch.abs(spec) ** 2).transpose(1, 2)  # [B, T, F]
        return torch.log(power @ mel.T + 1e-6)  # [B, T, n_mels]

    return F.l1_loss(_logmel(pred), _logmel(target))


def _spectral_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = 0.0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        win = torch.hann_window(n_fft, device=pred.device)
        p = torch.stft(pred, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        t = torch.stft(target, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        loss = loss + F.l1_loss(torch.abs(p), torch.abs(t))
    return loss / 3


def _save(path: Path, voc, spk_emb, disc, opt_g, opt_d, step: int, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "vocoder_config": voc.config() if hasattr(voc, "config") else {},
            "vocoder_state_dict": voc.state_dict(),
            "spk_emb_state_dict": spk_emb.state_dict(),
            "disc_state_dict": disc.state_dict(),
            "opt_g_state_dict": opt_g.state_dict(),
            "opt_d_state_dict": opt_d.state_dict(),
            "train_config": cfg,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.3 vocoder (GAN)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-ckpt", default=None, help="Optional .pt with vocoder_state_dict to initialize")
    ap.add_argument("--w-adv", type=float, default=1.0)
    ap.add_argument("--w-fm", type=float, default=1.0)
    ap.add_argument("--w-mel", type=float, default=2.0)
    ap.add_argument("--w-spec", type=float, default=1.0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    rows = load_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    voc = ChotuV03Vocoder().to(args.device).train()
    disc = CombinedDiscriminators().to(args.device).train()
    # Training-side speaker embedding (the released model's voice_table supplies
    # these vectors at inference time).
    spk_emb = torch.nn.Embedding(8, 128).to(args.device)
    opt_g = torch.optim.AdamW(
        list(voc.parameters()) + list(spk_emb.parameters()), lr=args.lr_g, betas=(0.8, 0.99)
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99))
    start_step = 0

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("vocoder_state_dict") or ck.get("state_dict") or ck
        missing, unexpected = voc.load_state_dict(sd, strict=False)
        print(f"[init] {args.init_ckpt}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["vocoder_state_dict"])
        if "spk_emb_state_dict" in ck:
            spk_emb.load_state_dict(ck["spk_emb_state_dict"])
        disc.load_state_dict(ck["disc_state_dict"])
        opt_g.load_state_dict(ck["opt_g_state_dict"])
        opt_d.load_state_dict(ck["opt_d_state_dict"])
        start_step = int(ck.get("step", 0))
        print(f"[resume] {args.resume} @ step {start_step}", flush=True)

    cfg = vars(args).copy()
    cfg["manifest"] = str(cfg["manifest"])
    cfg["out_dir"] = str(cfg["out_dir"])

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        batch_rows = [rows[int(rng.integers(0, len(rows)))] for _ in range(args.batch_size)]
        b = build_vocoder_batch(batch_rows, args.crop_frames, rng)
        wav_gt = b["wav"].to(args.device)
        fm = b["f_mask"].to(args.device)
        t_use = int(fm.sum(dim=1).min().item()) or args.crop_frames
        if t_use <= 2:
            continue
        t_use = min(t_use, args.crop_frames)
        n_samples = t_use * HOP_80HZ
        wav_gt = wav_gt[:, :n_samples]

        lf0 = b["lf0"].to(args.device)[:, :t_use]
        voi = b["voi"].to(args.device)[:, :t_use]
        mcep = b["mcep"].to(args.device)[:, :t_use]
        bap = b["bap"].to(args.device)[:, :t_use]
        energy = b["energy"].to(args.device)[:, :t_use]
        spk = b["spk"].to(args.device)
        dec_spk = spk_emb(spk)
        lat = torch.zeros(len(spk), t_use, 32, device=args.device)

        # ---- Discriminator step ----
        with torch.no_grad():
            wav_fake = voc(lf0, voi, mcep, bap, lat, energy, dec_spk)
        real_outs, _ = disc(wav_gt)
        fake_outs, _ = disc(wav_fake.detach())
        d_loss = disc_hinge_loss(real_outs, fake_outs)
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        # ---- Generator step ----
        wav_fake = voc(lf0, voi, mcep, bap, lat, energy, dec_spk)
        fake_outs, fake_fmaps = disc(wav_fake)
        with torch.no_grad():
            _, real_fmaps = disc(wav_gt)
        l_adv = gen_hinge_loss(fake_outs)
        l_fm = feature_matching_loss(fake_fmaps, real_fmaps)
        l_mel = _mel_l1(wav_fake, wav_gt)
        l_spec = _spectral_l1(wav_fake, wav_gt)
        g_loss = args.w_adv * l_adv + args.w_fm * l_fm + args.w_mel * l_mel + args.w_spec * l_spec
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 1.0)
        opt_g.step()

        if (step + 1) % args.log_every == 0:
            rec = {
                "step": step + 1,
                "g": round(float(g_loss), 4),
                "d": round(float(d_loss), 4),
                "adv": round(float(l_adv), 4),
                "fm": round(float(l_fm), 4),
                "mel": round(float(l_mel), 4),
                "spec": round(float(l_spec), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step + 1:5d}] g={rec['g']:.4f} d={rec['d']:.4f} adv={rec['adv']:.4f} "
                f"fm={rec['fm']:.4f} mel={rec['mel']:.4f} spec={rec['spec']:.4f}",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            _save(ckpt_dir / f"v03_voc_step{step + 1}.pt", voc, spk_emb, disc, opt_g, opt_d, step + 1, cfg)
            _save(ckpt_dir / "v03_voc_latest.pt", voc, spk_emb, disc, opt_g, opt_d, step + 1, cfg)
            print(f"[save] {ckpt_dir / 'v03_voc_latest.pt'}", flush=True)

    print(f"[done] steps={args.steps} elapsed={time.perf_counter() - t0:.1f}s out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
