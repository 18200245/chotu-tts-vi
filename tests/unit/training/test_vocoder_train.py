from __future__ import annotations

import json
import wave

import numpy as np
import pytest
import torch

from training import train_vocoder as tv_mod
from training.discriminators import (
    CombinedDiscriminators,
    disc_hinge_loss,
    feature_matching_loss,
    gen_hinge_loss,
)


def _write_wav(path, samples: np.ndarray, sr: int = 24000) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_manifest(tmp_path, n: int = 2):
    rows = []
    for i in range(n):
        frames = 40
        rng = np.random.default_rng(i)
        durs = np.full(8, frames // 8, dtype=np.int64)
        durs[0] += frames - int(durs.sum())
        wav = (0.2 * np.sin(2 * np.pi * 140 * np.arange(frames * 300) / 24000)).astype(np.float32)
        wav_path = tmp_path / f"w{i}.wav"
        _write_wav(wav_path, wav)
        npz = tmp_path / f"s{i}.npz"
        np.savez(
            npz,
            ids=rng.integers(1, 170, size=8).astype(np.int64),
            spk_id=np.int64(i % 8),
            durs=durs,
            mcep=rng.normal(size=(frames, 48)).astype(np.float32),
            bap=rng.random((frames, 5)).astype(np.float32),
            log_f0=rng.normal(5.0, 0.2, size=frames).astype(np.float32),
            voicing=rng.random(frames).astype(np.float32),
            energy=rng.normal(size=frames).astype(np.float32),
        )
        rows.append({"id": f"s{i}", "text": "hello", "audio_path": str(wav_path), "feat_path": str(npz), "spk_id": i % 8})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return manifest


def test_vocoder_batch_includes_wav(tmp_path):
    from training.dataset import build_vocoder_batch

    manifest = _make_manifest(tmp_path, 1)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    batch = build_vocoder_batch(rows, crop_frames=16, rng=np.random.default_rng(0))
    assert batch["wav"].shape == (1, 16 * 300)
    assert torch.isfinite(batch["wav"]).all()


def test_discriminators_forward_shapes():
    # Small configs keep this light; structure matches the full-size defaults.
    disc = CombinedDiscriminators(
        periods=(2, 3),
        mpd_channels=(8, 16),
        resolutions=((256, 64, 128),),
        mrd_channels=(8, 16),
    )
    wav = torch.randn(2, 1200) * 0.1
    outs, fmaps = disc(wav)
    assert len(outs) == 3  # 2 MPD + 1 MRD
    assert all(o.shape[0] == 2 for o in outs)
    assert all(torch.isfinite(o).all() for o in outs)
    assert len(fmaps) == 3

    full = CombinedDiscriminators()
    assert len(full.mpd.discs) == 5
    assert len(full.mrd.discs) == 3


def test_gan_losses_finite():
    real = [torch.randn(2, 10) for _ in range(3)]
    fake = [torch.randn(2, 10) for _ in range(3)]
    assert torch.isfinite(disc_hinge_loss(real, fake))
    assert torch.isfinite(gen_hinge_loss(fake))
    fm_fake = [[torch.randn(2, 4, 8) for _ in range(2)] for _ in range(3)]
    fm_real = [[torch.randn(2, 4, 8) for _ in range(2)] for _ in range(3)]
    assert torch.isfinite(feature_matching_loss(fm_fake, fm_real))


def test_vocoder_train_smoke(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 2)
    out = tmp_path / "run"

    # Tiny discriminators keep the smoke test light on low-memory machines;
    # production defaults are full-size.
    def tiny_disc():
        return CombinedDiscriminators(
            periods=(2,),
            mpd_channels=(8,),
            resolutions=((256, 64, 128),),
            mrd_channels=(8,),
        )

    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", tiny_disc)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--steps", "2",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "2",
            "--log-every", "1",
        ]
    )
    ckpt = out / "checkpoints" / "v03_voc_latest.pt"
    assert ckpt.exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["step"] == 2
    assert "vocoder_state_dict" in saved
    assert "disc_state_dict" in saved
    log = (out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(log[-1])
    assert np.isfinite(rec["g"]) and np.isfinite(rec["d"])
