"""Chotu-TTS v0.3 vocoder / end-to-end training.

Stages (v0.3 recipe):
  3: vocoder only      - GAN + reconstruction + WSS + UTMOS
  4: end-to-end        - full predictor + vocoder, nothing frozen,
                         predictor loss + GAN + reconstruction + WSS + UTMOS

(WSS = WeSpeaker speaker similarity; UTMOS = predicted MOS. Both are optional
and lazy: pass --w-wss / --w-utmos > 0 to enable.)

Data comes from the same manifest contract as training/train.py (feat npz +
audio_path). Usage:

    python training/train_vocoder.py --manifest out/manifest_with_feats.jsonl \\
        --out-dir runs/v03_s3 --stage 3 --steps 1000

    python training/train_vocoder.py --manifest out/manifest_with_feats.jsonl \\
        --out-dir runs/v03_s4 --stage 4 --init-predictor runs/v03_s2/checkpoints/v03_s2_latest.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.v03 import ChotuV03Predictor, ChotuV03Vocoder
from training.config import TrainConfig, lr_scale
from training.dataset import HOP_80HZ, build_vocoder_batch, load_manifest
from training.discriminators import (
    CombinedDiscriminators,
    disc_hinge_loss,
    feature_matching_loss,
    gen_hinge_loss,
)
from training.eval import audio_metrics, duration_eval
from training.perceptual import PerceptualLosses
from training.train import _loss_from_outputs, _split, predictor_outputs

FS = 24000
DEC_SPK_DIM = 128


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


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def _init_voice_table_from_spk_emb(predictor, ck: dict) -> tuple[int, int] | None:
    """Copy a trained speaker table into the decoder half of voice_table."""
    sd = ck.get("spk_emb_state_dict")
    if not sd or "weight" not in sd:
        return None
    w = sd["weight"]
    vt = predictor.voice_table
    enc_dim = predictor.enc_dim
    n = min(w.shape[0], vt.shape[0])
    d = min(w.shape[1], vt.shape[1] - enc_dim)
    with torch.no_grad():
        vt[:n, enc_dim : enc_dim + d] = w[:n, :d].to(vt.device, vt.dtype)
    return n, d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.3 vocoder / E2E")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", type=int, choices=[3, 4], default=3,
                    help="3: vocoder only; 4: end-to-end (predictor + vocoder)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--lr-voc-mult", type=float, default=None,
                    help="Vocoder LR multiplier (default: 1.0 stage 3, 0.25 stage 4)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="Stop (and save) after this wall-clock budget; 0 = no limit")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-ckpt", default=None, help="Optional .pt with vocoder_state_dict to initialize")
    ap.add_argument("--init-predictor", default=None,
                    help="Stage 4: predictor checkpoint (e.g. runs/v03_s2/checkpoints/v03_s2_latest.pt)")
    ap.add_argument("--init-voice-table", action=argparse.BooleanOptionalAction, default=True,
                    help="Stage 4: copy --init-ckpt speaker vectors into voice_table[:, enc_dim:]")
    ap.add_argument("--disc-size", choices=["full", "small"], default="full",
                    help="small = low-memory discriminator config for CPU boxes")
    ap.add_argument("--w-adv", type=float, default=1.0)
    ap.add_argument("--w-fm", type=float, default=1.0)
    ap.add_argument("--w-mel", type=float, default=2.0)
    ap.add_argument("--w-spec", type=float, default=1.0)
    ap.add_argument("--w-pred", type=float, default=1.0, help="Stage 4: predictor feature/duration loss weight")
    ap.add_argument("--pred-w-latent", type=float, default=0.0,
                    help="Stage 4: weight of the latent->0 regularizer (default 0: latent feeds the vocoder)")
    ap.add_argument("--w-wss", type=float, default=0.0, help="Speaker-similarity loss weight (0 = off)")
    ap.add_argument("--wss-every", type=int, default=1,
                    help="Apply the WSS loss every N steps (1 = every step)")
    ap.add_argument("--w-utmos", type=float, default=0.0, help="UTMOS loss weight (0 = off)")
    ap.add_argument("--utmos-every", type=int, default=1,
                    help="Apply the UTMOS loss every N steps (1 = every step)")
    ap.add_argument("--eval-every", type=int, default=100, help="Held-out eval interval (0 = off)")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--eval-wss", action="store_true", help="Load WeSpeaker for eval even if not a training loss")
    ap.add_argument("--eval-utmos", action="store_true", help="Load UTMOS for eval even if not a training loss")
    ap.add_argument("--perceptual-device", default=None,
                    help="Device for WSS/UTMOS models (default: --device; 'cpu' saves GPU memory)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    rows = load_manifest(args.manifest)
    train_rows, val_rows = _split(rows, args.val_fraction, args.seed)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    num_speakers = max(int(r.get("spk_id", 0)) for r in rows) + 1
    voc = ChotuV03Vocoder().to(args.device).train()
    if args.disc_size == "small":
        disc = CombinedDiscriminators(
            periods=(2, 3),
            mpd_channels=(8, 16),
            resolutions=((512, 128, 256),),
            mrd_channels=(8, 16),
        ).to(args.device).train()
    else:
        disc = CombinedDiscriminators().to(args.device).train()

    spk_emb = None
    predictor = None
    if args.stage == 3:
        # Training-side speaker table; at inference the decoder uses the
        # model's voice_table (defined by the data the user provides).
        spk_emb = torch.nn.Embedding(num_speakers, DEC_SPK_DIM).to(args.device)
    else:
        predictor = ChotuV03Predictor().to(args.device).train()

    voc_mult = args.lr_voc_mult
    if voc_mult is None:
        voc_mult = 0.25 if args.stage == 4 else 1.0
    if args.stage == 3:
        gen_groups = [{"params": list(voc.parameters()) + list(spk_emb.parameters()), "lr": args.lr_g}]
    else:
        gen_groups = [
            {"params": list(predictor.parameters()), "lr": args.lr_g},
            {"params": list(voc.parameters()), "lr": args.lr_g * voc_mult},
        ]
    opt_g = torch.optim.AdamW(gen_groups, betas=(0.8, 0.99), weight_decay=args.weight_decay)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=args.weight_decay)
    for group in list(opt_g.param_groups) + list(opt_d.param_groups):
        group["base_lr"] = group["lr"]
    gen_params = [p for g in opt_g.param_groups for p in g["params"]]
    n_gen = sum(p.numel() for p in gen_params)
    n_disc = sum(p.numel() for p in disc.parameters())
    print(
        f"[stage {args.stage}] trainable: generator {n_gen:,} params "
        f"(vocoder lr x{voc_mult:g}), discriminator {n_disc:,} params",
        flush=True,
    )
    start_step = 0

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("vocoder_state_dict") or ck.get("state_dict") or ck
        missing, unexpected = voc.load_state_dict(sd, strict=False)
        print(f"[init] {args.init_ckpt}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    if args.init_predictor:
        ck = torch.load(args.init_predictor, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict") or ck.get("predictor_state_dict") or ck
        missing, unexpected = predictor.load_state_dict(sd, strict=False)
        print(
            f"[init-predictor] {args.init_predictor}: missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )

    if args.stage == 4 and args.init_ckpt and args.init_voice_table and predictor is not None:
        vck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        res = _init_voice_table_from_spk_emb(predictor, vck)
        if res is not None:
            print(
                f"[init] voice_table[:, {predictor.enc_dim}:] <- spk_emb "
                f"({res[0]} rows, {res[1]} dims)",
                flush=True,
            )

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["vocoder_state_dict"])
        if spk_emb is not None and "spk_emb_state_dict" in ck:
            spk_emb.load_state_dict(ck["spk_emb_state_dict"])
        if predictor is not None and "predictor_state_dict" in ck:
            predictor.load_state_dict(ck["predictor_state_dict"])
        disc.load_state_dict(ck["disc_state_dict"])
        for name, opt, key in (("opt_g", opt_g, "opt_g_state_dict"), ("opt_d", opt_d, "opt_d_state_dict")):
            try:
                opt.load_state_dict(ck[key])
            except Exception as e:  # param groups changed between stages
                print(f"[resume] {name} state skipped: {e}", flush=True)
        bases_g = [args.lr_g] + [args.lr_g * voc_mult] * (len(opt_g.param_groups) - 1)
        for group, base in zip(opt_g.param_groups, bases_g):
            group["base_lr"] = base
        for group in opt_d.param_groups:
            group["base_lr"] = args.lr_d
        start_step = int(ck.get("step", 0))
        print(f"[resume] {args.resume} @ step {start_step}", flush=True)
        if start_step >= args.steps:
            print(
                f"[resume] checkpoint is at step {start_step} >= --steps {args.steps}; "
                "nothing to train. --steps is the TOTAL step count, not additional.",
                flush=True,
            )

    perceptual = None
    if args.w_wss > 0 or args.w_utmos > 0 or args.eval_wss or args.eval_utmos:
        perceptual = PerceptualLosses(
            device=args.perceptual_device or args.device,
            wss=args.w_wss > 0 or args.eval_wss,
            utmos=args.w_utmos > 0 or args.eval_utmos,
        )
        print(
            f"[perceptual] device={args.perceptual_device or args.device} "
            f"wss={args.w_wss > 0 or args.eval_wss} "
            f"utmos={args.w_utmos > 0 or args.eval_utmos}",
            flush=True,
        )

    pred_cfg = TrainConfig(
        manifest=Path(args.manifest),
        out_dir=out_dir,
        stage=3,
        dur_loss="mse",
        w_latent=args.pred_w_latent,
    )

    cfg = vars(args).copy()
    cfg["manifest"] = str(cfg["manifest"])
    cfg["out_dir"] = str(cfg["out_dir"])

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        scale = lr_scale(step, args.steps, args.warmup_steps, args.min_lr_ratio, args.lr_schedule)
        for group in opt_g.param_groups:
            group["lr"] = group["base_lr"] * scale
        for group in opt_d.param_groups:
            group["lr"] = group["base_lr"] * scale
        batch_rows = [train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(args.batch_size)]
        b = build_vocoder_batch(batch_rows, args.crop_frames, rng)
        b = {k: v.to(args.device) for k, v in b.items()}
        wav_gt = b["wav"].to(args.device)
        fm = b["f_mask"].to(args.device)
        t_use = int(fm.sum(dim=1).min().item()) or args.crop_frames
        if t_use <= 2:
            continue
        t_use = min(t_use, args.crop_frames)
        n_samples = t_use * HOP_80HZ
        wav_gt = wav_gt[:, :n_samples]

        p_loss = None
        p_parts: dict[str, float] = {}
        if args.stage == 3:
            lf0 = b["lf0"].to(args.device)[:, :t_use]
            voi = b["voi"].to(args.device)[:, :t_use]
            mcep = b["mcep"].to(args.device)[:, :t_use]
            bap = b["bap"].to(args.device)[:, :t_use]
            energy = b["energy"].to(args.device)[:, :t_use]
            spk = b["spk"].to(args.device)
            dec_spk = spk_emb(spk)
            lat = torch.zeros(len(spk), t_use, 32, device=args.device)
        else:
            out = predictor_outputs(predictor, b)
            p_loss, p_parts = _loss_from_outputs(out, b, pred_cfg)
            lf0 = out["lf0"][:, :t_use]
            voi = out["voi"][:, :t_use]
            mcep = out["mcep"][:, :t_use]
            bap = out["bap"][:, :t_use]
            energy = out["energy"][:, :t_use]
            lat = out["latent"][:, :t_use]
            dec_spk = out["dec_spk"]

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
        parts: dict[str, float] = {}
        if p_loss is not None:
            g_loss = g_loss + args.w_pred * p_loss
            parts["pred"] = float(p_loss.detach())
        if perceptual is not None:
            use_wss = args.w_wss > 0 and (step + 1) % max(args.wss_every, 1) == 0
            use_utmos = args.w_utmos > 0 and (step + 1) % max(args.utmos_every, 1) == 0
            if use_wss or use_utmos:
                perc = perceptual(
                    wav_fake, wav_gt, FS, use_wss=use_wss, use_utmos=use_utmos
                )
                if "wss" in perc:
                    g_loss = g_loss + args.w_wss * perc["wss"].to(g_loss.device)
                    parts["wss"] = float(perc["wss"].detach())
                if "utmos" in perc:
                    g_loss = g_loss + args.w_utmos * perc["utmos"].to(g_loss.device)
                    parts["utmos"] = float(perc["utmos"].detach())

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(gen_params, 1.0)
        opt_g.step()

        if (step + 1) % args.log_every == 0:
            v = lambda x: round(x.detach().item(), 4)  # noqa: E731
            rec = {
                "step": step + 1,
                "stage": args.stage,
                "g": v(g_loss),
                "d": v(d_loss),
                "adv": v(l_adv),
                "fm": v(l_fm),
                "mel": v(l_mel),
                "spec": v(l_spec),
                **parts,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            extra = " ".join(f"{k}={val:.4f}" for k, val in parts.items())
            print(
                f"[step {step + 1:5d}] g={rec['g']:.4f} d={rec['d']:.4f} adv={rec['adv']:.4f} "
                f"fm={rec['fm']:.4f} mel={rec['mel']:.4f} spec={rec['spec']:.4f} {extra}",
                flush=True,
            )

        if args.eval_every and (step + 1) % args.eval_every == 0:
            voc.eval()
            if predictor is not None:
                predictor.eval()
            with torch.inference_mode():
                eb = build_vocoder_batch(val_rows, args.crop_frames, np.random.default_rng(1234))
                eb = {k: v.to(args.device) for k, v in eb.items()}
                wav_gt_e = eb["wav"].to(args.device)
                fm_e = eb["f_mask"].to(args.device)
                t_e = int(fm_e.sum(dim=1).min().item()) or args.crop_frames
                t_e = min(max(t_e, 1), args.crop_frames)
                wav_gt_e = wav_gt_e[:, : t_e * HOP_80HZ]
                if args.stage == 3:
                    dec_spk_e = spk_emb(eb["spk"].to(args.device))
                    lat_e = torch.zeros(len(eb["spk"]), t_e, 32, device=args.device)
                    wav_fake_e = voc(
                        eb["lf0"].to(args.device)[:, :t_e],
                        eb["voi"].to(args.device)[:, :t_e],
                        eb["mcep"].to(args.device)[:, :t_e],
                        eb["bap"].to(args.device)[:, :t_e],
                        lat_e,
                        eb["energy"].to(args.device)[:, :t_e],
                        dec_spk_e,
                    )
                else:
                    out_e = predictor_outputs(predictor, eb)
                    wav_fake_e = voc(
                        out_e["lf0"][:, :t_e],
                        out_e["voi"][:, :t_e],
                        out_e["mcep"][:, :t_e],
                        out_e["bap"][:, :t_e],
                        out_e["latent"][:, :t_e],
                        out_e["energy"][:, :t_e],
                        out_e["dec_spk"],
                    )
                metrics = audio_metrics(wav_fake_e, wav_gt_e, FS, perceptual)
                if args.stage == 4:
                    metrics.update(duration_eval(predictor, eb))
            voc.train()
            if predictor is not None:
                predictor.train()
            rec_e = {"step": step + 1, "stage": args.stage,
                     **{k: round(v, 4) for k, v in metrics.items()}}
            with (out_dir / "eval_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec_e) + "\n")
            print(
                f"[eval {step + 1:5d}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
                flush=True,
            )

        budget_hit = bool(args.max_minutes) and (time.perf_counter() - t0 >= args.max_minutes * 60)
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps or budget_hit:
            state = {
                "stage": args.stage,
                "step": step + 1,
                "vocoder_config": voc.config() if hasattr(voc, "config") else {},
                "vocoder_state_dict": voc.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "opt_g_state_dict": opt_g.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
                "train_config": cfg,
            }
            if spk_emb is not None:
                state["spk_emb_state_dict"] = spk_emb.state_dict()
            if predictor is not None:
                state["predictor_config"] = predictor.config()
                state["predictor_state_dict"] = predictor.state_dict()
            path = ckpt_dir / f"v03_s{args.stage}_step{step + 1}.pt"
            _save(path, state)
            _save(ckpt_dir / f"v03_s{args.stage}_latest.pt", state)
            print(f"[save] {ckpt_dir / f'v03_s{args.stage}_latest.pt'}", flush=True)

        if budget_hit:
            print(f"[budget] {args.max_minutes} min reached at step {step + 1}; saved", flush=True)
            break

    print(f"[done] steps={args.steps} elapsed={time.perf_counter() - t0:.1f}s out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
