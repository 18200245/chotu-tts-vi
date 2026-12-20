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
    import soundfile as sf

    from training.dataset import build_vocoder_batch

    manifest = _make_manifest(tmp_path, 1)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    batch = build_vocoder_batch(rows, crop_frames=16, rng=np.random.default_rng(0))
    assert batch["wav"].shape == (1, 16 * 300)
    assert torch.isfinite(batch["wav"]).all()
    # Waveform crop is aligned with the feature crop.
    src, _ = sf.read(rows[0]["audio_path"], dtype="float32")
    start = int(batch["starts"][0]) * 300
    np.testing.assert_allclose(batch["wav"][0].numpy(), src[start : start + 16 * 300], atol=1e-6)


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
    ckpt = out / "checkpoints" / "v03_s3_latest.pt"
    assert ckpt.exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["stage"] == 3
    assert saved["step"] == 2
    assert "vocoder_state_dict" in saved
    assert "disc_state_dict" in saved
    log = (out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(log[-1])
    assert np.isfinite(rec["g"]) and np.isfinite(rec["d"])


class _StubPerceptual:
    def __init__(self, device="cpu", wss=False, utmos=False):
        self.wss = wss
        self.utmos = utmos

    def __call__(self, fake, real, sr, use_wss=True, use_utmos=True):
        out = {}
        if use_wss:
            out["wss"] = 1.0 - fake.mean() * 0
        if use_utmos:
            out["utmos"] = -fake.mean() * 0 - 3.0
        return out


def _tiny_disc():
    return CombinedDiscriminators(
        periods=(2,),
        mpd_channels=(8,),
        resolutions=((256, 64, 128),),
        mrd_channels=(8,),
    )


def test_vocoder_stage3_perceptual_losses(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 2)
    out = tmp_path / "run"
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    monkeypatch.setattr(tv_mod, "PerceptualLosses", _StubPerceptual)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--w-wss", "1.0",
            "--w-utmos", "1.0",
            "--eval-every", "1",
        ]
    )
    rec = json.loads((out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert "wss" in rec and "utmos" in rec
    eval_rec = json.loads((out / "eval_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert {"mel_sim", "wss_sim", "utmos"} <= set(eval_rec)
    saved = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    assert "predictor_state_dict" in saved


def test_perceptual_loss_every_n_steps(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    monkeypatch.setattr(tv_mod, "PerceptualLosses", _StubPerceptual)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--steps", "2",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "2",
            "--log-every", "1",
            "--w-utmos", "1.0",
            "--utmos-every", "2",
            "--w-wss", "1.0",
            "--wss-every", "2",
            "--eval-every", "0",
        ]
    )
    recs = [json.loads(x) for x in (out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()]
    assert "utmos" not in recs[0] and "wss" not in recs[0]  # step 1: skipped
    assert "utmos" in recs[1] and "wss" in recs[1]          # step 2: applied


def test_stage3_voice_table_init(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    from chotu_tts.models.v03 import ChotuV03Vocoder

    voc_sd = ChotuV03Vocoder().state_dict()
    spk_w = torch.ones(8, 128)
    init_ck = tmp_path / "s3.pt"
    torch.save(
        {
            "stage": 3,
            "vocoder_config": {},
            "vocoder_state_dict": voc_sd,
            "spk_emb_state_dict": {"weight": spk_w},
        },
        init_ck,
    )

    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--warmup-steps", "0",
            "--lr-voc-mult", "0.25",
            "--lr-g", "0",
            "--lr-d", "0",
            "--init-ckpt", str(init_ck),
        ]
    )
    saved = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    vt = saved["predictor_state_dict"]["voice_table"]
    enc_dim = 96
    # lr=0, so the initialized values survive the one optimizer step.
    assert torch.allclose(vt[:8, enc_dim:], torch.ones(8, 128))  # dec half initialized


def test_stage3_vocoder_lr_multiplier(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--warmup-steps", "0",
            "--lr-voc-mult", "0.25",
        ]
    )
    saved = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    groups = saved["opt_g_state_dict"]["param_groups"]
    assert len(groups) == 2
    assert groups[0]["lr"] == pytest.approx(4 * groups[1]["lr"])


def test_stage3_no_init_voice_table(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    from chotu_tts.models.v03 import ChotuV03Vocoder

    init_ck = tmp_path / "s3.pt"
    torch.save(
        {
            "vocoder_config": {},
            "vocoder_state_dict": ChotuV03Vocoder().state_dict(),
            "spk_emb_state_dict": {"weight": torch.ones(8, 128)},
        },
        init_ck,
    )
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--no-init-voice-table",
            "--init-ckpt", str(init_ck),
        ]
    )
    saved = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    vt = saved["predictor_state_dict"]["voice_table"]
    assert not torch.allclose(vt[:8, 96:], torch.ones(8, 128))


def test_vocoder_stage3_e2e_smoke(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "1",
        ]
    )
    saved = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    assert saved["stage"] == 3
    assert "predictor_state_dict" in saved
    rec = json.loads((out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert np.isfinite(rec["g"]) and np.isfinite(rec["pred"])
    eval_rec = json.loads((out / "eval_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert "mel_sim" in eval_rec
    assert {"dur_mae", "dur_r", "dur_ratio"} <= set(eval_rec)


def test_freeze_pred_steps_bitwise_then_trains(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run"
    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)

    # Track predictor.train(mode) calls to ensure eval doesn't un-eval while frozen.
    train_calls: list[bool] = []
    orig_pred_cls = tv_mod.ChotuV03Predictor

    class SpyPredictor(orig_pred_cls):
        def train(self, mode: bool = True):
            train_calls.append(mode)
            return super().train(mode)

    monkeypatch.setattr(tv_mod, "ChotuV03Predictor", SpyPredictor)

    # Single run crossing --freeze-pred-steps 2 with eval running every step.
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "4",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "1",
            "--freeze-pred-steps", "2",
        ]
    )
    step1 = torch.load(out / "checkpoints" / "v03_s3_step1.pt", map_location="cpu", weights_only=False)
    step2 = torch.load(out / "checkpoints" / "v03_s3_step2.pt", map_location="cpu", weights_only=False)
    step3 = torch.load(out / "checkpoints" / "v03_s3_step3.pt", map_location="cpu", weights_only=False)
    step4 = torch.load(out / "checkpoints" / "v03_s3_step4.pt", map_location="cpu", weights_only=False)

    # Frozen steps (1 -> 2): predictor bitwise unchanged, vocoder trained, pred=0.0.
    for k in step1["predictor_state_dict"]:
        assert torch.equal(step1["predictor_state_dict"][k], step2["predictor_state_dict"][k]), k
    assert any(
        not torch.equal(step1["vocoder_state_dict"][k], step2["vocoder_state_dict"][k])
        for k in step1["vocoder_state_dict"]
        if step1["vocoder_state_dict"][k].is_floating_point()
    )

    # Unfrozen steps (2 -> 3 -> 4): predictor trains.
    changed_2_3 = [
        k for k in step2["predictor_state_dict"]
        if step2["predictor_state_dict"][k].is_floating_point()
        and not torch.equal(step2["predictor_state_dict"][k], step3["predictor_state_dict"][k])
    ]
    changed_3_4 = [
        k for k in step3["predictor_state_dict"]
        if step3["predictor_state_dict"][k].is_floating_point()
        and not torch.equal(step3["predictor_state_dict"][k], step4["predictor_state_dict"][k])
    ]
    assert len(changed_2_3) > 0 and len(changed_3_4) > 0

    recs = [json.loads(x) for x in (out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()]
    assert recs[0]["pred"] == 0.0 and recs[1]["pred"] == 0.0
    assert recs[2]["pred"] > 0.0 and recs[3]["pred"] > 0.0

    # Eval must not call predictor.train(True) during frozen steps 0..1.
    # Sequence: init(True), freeze(False), eval1(False), eval2(False), unfreeze(True),
    # eval3(False), post-eval3(True), eval4(False), post-eval4(True).
    assert train_calls == [True, False, False, False, True, False, True, False, True]


@pytest.mark.parametrize("amp", ["none", "fp16", "bf16"])
def test_vocoder_train_amp_smoke_cpu(tmp_path, capsys, amp):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / f"run_{amp}"
    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--disc-size", "small",
            "--device", "cpu",
            "--amp", amp,
        ]
    )
    captured = capsys.readouterr().out
    if amp == "fp16":
        assert "falling back to none" in captured
    elif amp == "bf16":
        assert "[amp] mode=bf16" in captured
    rec = json.loads((out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert np.isfinite(rec["g"]) and np.isfinite(rec["d"])


def test_vocoder_grad_scaler_order_mocked_cuda(tmp_path, monkeypatch):
    manifest = _make_manifest(tmp_path, 1)
    out = tmp_path / "run_scaler"
    scalers: list[list[str]] = []

    class _FakeScaler:
        def __init__(self, device_type, enabled=True):
            assert device_type == "cuda" and enabled is True
            self.events: list[str] = ["init"]
            scalers.append(self.events)

        def scale(self, loss):
            self.events.append("scale")
            return loss

        def unscale_(self, opt):
            self.events.append("unscale_")

        def step(self, opt):
            self.events.append("step")
            opt.step()

        def update(self):
            self.events.append("update")

    monkeypatch.setattr(tv_mod, "CombinedDiscriminators", _tiny_disc)
    monkeypatch.setattr(
        tv_mod,
        "_resolve_amp",
        lambda device, amp: (True, torch.float16, "cuda", True),
    )
    monkeypatch.setattr(torch.amp, "GradScaler", _FakeScaler)
    monkeypatch.setattr(torch.amp, "autocast", lambda **kwargs: tv_mod.nullcontext())

    tv_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--device", "cpu",
            "--amp", "fp16",
        ]
    )
    assert len(scalers) == 2
    assert scalers[0] == ["init", "scale", "unscale_", "step", "update"]
    assert scalers[1] == ["init", "scale", "unscale_", "step", "update"]

