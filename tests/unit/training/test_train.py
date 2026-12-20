from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from training import train as train_mod
from training.dataset import build_batch, frame_positions, load_manifest
from training.losses import delta_std_loss, duration_loss, duration_metrics, masked_l1


def _make_sample(tmp_path, idx: int, p: int = 8, frames: int = 40):
    rng = np.random.default_rng(idx)
    durs = rng.integers(3, 8, size=p).astype(np.int64)
    # Make durations sum to the frame count for a clean mapping.
    durs[-1] += max(0, frames - int(durs.sum()))
    npz = tmp_path / f"s{idx}.npz"
    np.savez(
        npz,
        ids=rng.integers(1, 170, size=p).astype(np.int64),
        spk_id=np.int64(idx % 8),
        durs=durs,
        mcep=rng.normal(size=(frames, 48)).astype(np.float32),
        bap=rng.random((frames, 5)).astype(np.float32),
        log_f0=rng.normal(5.0, 0.2, size=frames).astype(np.float32),
        voicing=rng.random(frames).astype(np.float32),
        energy=rng.normal(size=frames).astype(np.float32),
    )
    return npz


def _make_manifest(tmp_path, n: int = 4) -> tuple:
    rows = []
    for i in range(n):
        npz = _make_sample(tmp_path, i)
        rows.append({"id": f"s{i}", "text": "hello", "feat_path": str(npz), "spk_id": i % 8})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return manifest, rows


def test_load_manifest(tmp_path):
    manifest, rows = _make_manifest(tmp_path, 3)
    loaded = load_manifest(manifest)
    assert len(loaded) == 3
    assert loaded[0]["id"] == "s0"


def test_frame_positions_maps_to_phonemes():
    durs = np.array([5, 5, 5], dtype=np.int64)
    phon, pos = frame_positions(durs, start=0, n_frames=15)
    assert phon.tolist() == [0] * 5 + [1] * 5 + [2] * 5
    assert pos.shape == (15, 6)
    assert np.isfinite(pos).all()


def test_build_batch_shapes(tmp_path):
    _, rows = _make_manifest(tmp_path, 2)
    rng = np.random.default_rng(0)
    batch = build_batch(rows, crop_frames=16, rng=rng)
    assert batch["ids"].shape[0] == 2
    assert batch["pos"].shape == (2, 16, 6)
    assert batch["mcep"].shape == (2, 16, 48)
    assert batch["f_mask"].shape == (2, 16)
    assert batch["p_mask"].sum() > 0


def test_loss_masking():
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    target = torch.zeros(1, 3)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    # Only the first frame contributes: |1 - 0| / 1
    assert masked_l1(pred, target, mask).item() == pytest.approx(1.0)
    assert masked_l1(pred, target, torch.zeros(1, 3)).item() == pytest.approx(0.0)


def test_crop_bounds(tmp_path):
    manifest, rows = _make_manifest(tmp_path, 2)
    batch = build_batch(rows, crop_frames=16, rng=np.random.default_rng(1))
    assert (batch["f_mask"].sum(dim=1) == 16).all()
    for bi, row in enumerate(rows):
        with np.load(row["feat_path"]) as z:
            t = z["mcep"].shape[0]
            assert (batch["p2f"][bi] < len(z["ids"])).all()
            # batch features must be a contiguous slice of the source features
            src = z["mcep"]
        found = any(
            np.allclose(batch["mcep"][bi].numpy(), src[s : s + 16])
            for s in range(0, t - 16 + 1)
        )
        assert found


def test_losses_finite():
    pred = torch.randn(2, 10)
    target = torch.randn(2, 10)
    mask = torch.ones(2, 10)
    assert torch.isfinite(delta_std_loss(pred, target, mask))
    assert torch.isfinite(masked_l1(pred, target, mask))
    durs = torch.randint(1, 6, (2, 4))
    assert torch.isfinite(duration_loss(torch.randn(2, 4), durs, torch.ones(2, 4)))


def test_train_smoke_and_resume(tmp_path):
    manifest, _ = _make_manifest(tmp_path, 4)
    out = tmp_path / "run"
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--steps", "3",
            "--batch-size", "2",
            "--crop-frames", "16",
            "--save-every", "3",
            "--log-every", "1",
            "--val-every", "3",
            "--val-fraction", "0.5",
        ]
    )
    ckpt = out / "checkpoints" / "v03_s3_latest.pt"
    assert ckpt.exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["step"] == 3
    assert "model_config" in saved
    log_lines = (out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) >= 1
    assert np.isfinite(json.loads(log_lines[-1])["loss"])

    # Resume for 2 more steps.
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--steps", "5",
            "--batch-size", "2",
            "--crop-frames", "16",
            "--save-every", "2",
            "--log-every", "1",
            "--val-every", "100",
            "--resume", str(ckpt),
        ]
    )
    resumed = torch.load(out / "checkpoints" / "v03_s3_latest.pt", map_location="cpu", weights_only=False)
    assert resumed["step"] == 5


def test_missing_feat_path_errors(tmp_path):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({"id": "x", "text": "hi"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="feat_path"):
        build_batch(load_manifest(manifest), crop_frames=8, rng=np.random.default_rng(0))


def test_duration_loss_mse_default():
    pred = torch.zeros(1, 2)
    durs = torch.ones(1, 2, dtype=torch.long)
    mask = torch.ones(1, 2)
    assert duration_loss(pred, durs, mask).item() == pytest.approx(0.0)
    pred = torch.full((1, 2), 1.0)
    assert duration_loss(pred, durs, mask).item() == pytest.approx(1.0)  # MSE
    assert duration_loss(pred, durs, mask, mode="l1").item() == pytest.approx(1.0)


def test_duration_metrics_perfect_prediction():
    durs = torch.tensor([[2, 3, 5]])
    log_dur = torch.log(durs.float())
    m = duration_metrics(log_dur, durs, torch.ones(1, 3))
    assert m["dur_mae"] == pytest.approx(0.0, abs=1e-5)
    assert m["dur_r"] == pytest.approx(1.0, abs=1e-4)
    assert m["dur_ratio"] == pytest.approx(1.0)


TINY_PRED = {
    "enc_dim": 16, "enc_heads": 2, "enc_loops": 1, "enc_window": 4, "enc_lookahead": 1,
    "dec_dim": 16, "dec_heads": 2, "dec_loops": 1, "dec_window": 4, "dec_lookahead": 1,
}


def test_stage1_scope_head_freezes_all_but_dur_head():
    from chotu_tts.models.v03 import ChotuV03Predictor

    model = ChotuV03Predictor(TINY_PRED)
    trainable = train_mod._apply_stage_freezing(model, 1, "head")
    assert trainable
    assert all(n.startswith("dur_head") for n in trainable)
    assert not any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("dur_head"))


def test_stage1_scope_encoder_trains_duration_path():
    from chotu_tts.models.v03 import ChotuV03Predictor

    model = ChotuV03Predictor(TINY_PRED)
    trainable = train_mod._apply_stage_freezing(model, 1, "encoder")
    roots = {n.split(".")[0] for n in trainable}
    assert roots == {"emb", "encoder", "dur_head", "voice_table"}
    assert not any(n.startswith(("decoder", "dec_in", "out_head")) for n in trainable)


def test_stage2_trains_predictor_decoder_path():
    from chotu_tts.models.v03 import ChotuV03Predictor

    model = ChotuV03Predictor(TINY_PRED)
    trainable = train_mod._apply_stage_freezing(model, 2)
    roots = {n.split(".")[0] for n in trainable}
    assert roots == {"dec_in", "dec_spk_proj", "dec_film", "decoder", "out_head"}
    assert not any(n.startswith(("emb", "encoder", "dur_head", "voice_table")) for n in trainable)


def test_stage3_freezes_voice_table_only():
    from chotu_tts.models.v03 import ChotuV03Predictor

    model = ChotuV03Predictor(TINY_PRED)
    trainable = train_mod._apply_stage_freezing(model, 3)
    assert not any(n.startswith("voice_table") for n in trainable)
    assert any(n.startswith("encoder") for n in trainable)
    assert any(n.startswith("decoder") for n in trainable)
    assert any(n.startswith("dur_head") for n in trainable)


def test_mel_similarity_and_audio_metrics():
    from training.eval import audio_metrics, mel_similarity

    torch.manual_seed(0)
    wav = torch.randn(1, 2400) * 0.1
    assert mel_similarity(wav, wav).item() == pytest.approx(1.0, abs=1e-4)
    assert mel_similarity(wav, torch.randn(1, 2400) * 0.1).item() < 0.99

    class StubPerceptual:
        def __call__(self, fake, real, sr):
            return {"wss": torch.tensor(0.2), "utmos": torch.tensor(-3.5)}

    m = audio_metrics(wav, wav, 24000, StubPerceptual())
    assert m["mel_sim"] == pytest.approx(1.0, abs=1e-4)
    assert m["wss_sim"] == pytest.approx(0.8)
    assert m["utmos"] == pytest.approx(3.5)


def test_lr_scale_cosine():
    from training.config import lr_scale

    assert lr_scale(0, 100, warmup_steps=10) == pytest.approx(0.1)
    assert lr_scale(10, 100, warmup_steps=10) == pytest.approx(1.0)
    assert lr_scale(50, 100, warmup_steps=10, min_ratio=0.1) == pytest.approx(0.628, abs=0.01)
    assert lr_scale(99, 100, warmup_steps=10, min_ratio=0.1) == pytest.approx(0.1, abs=0.01)
    assert lr_scale(5, 100, schedule="constant") == 1.0


def test_bap_loss_is_l1():
    from training.train import _bap_loss

    pred = torch.tensor([[[0.999, 0.999]]])
    target = torch.ones(1, 1, 2)
    mask = torch.ones(1, 1)  # [B, T]
    l1 = _bap_loss(pred, target, mask).item()
    assert l1 == pytest.approx(0.002, abs=1e-6)
    # The old BCE-with-logits on the squashed value has a large floor.
    old = torch.nn.functional.binary_cross_entropy_with_logits(pred, target).item()
    assert old > 0.3
    assert old > 100 * l1


def test_latent_weight_zero_removes_term(tmp_path):
    from training.config import TrainConfig

    _, rows = _make_manifest(tmp_path, 1)
    batch = build_batch(rows, crop_frames=8, rng=np.random.default_rng(0))
    b, t = batch["ids"].shape[0], batch["f_mask"].shape[1]
    out = {
        "log_dur": torch.zeros(b, batch["ids"].shape[1]),
        "lf0": torch.zeros_like(batch["lf0"]),
        "voi": torch.zeros_like(batch["voi"]),
        "mcep": torch.zeros_like(batch["mcep"]),
        "bap": torch.full_like(batch["bap"], 0.5),
        "latent": torch.ones(b, t, 32),
        "energy": torch.zeros_like(batch["energy"]),
        "dec_spk": torch.zeros(b, 128),
    }
    base = dict(manifest=tmp_path / "m.jsonl", out_dir=tmp_path, stage=3)
    l0, _ = train_mod._loss_from_outputs(out, batch, TrainConfig(**base, w_latent=0.0))
    l1, _ = train_mod._loss_from_outputs(out, batch, TrainConfig(**base, w_latent=0.1))
    assert l0 < l1  # the latent regularizer contributes when enabled


def test_train_stage1_smoke(tmp_path):
    manifest, _ = _make_manifest(tmp_path, 2)
    out = tmp_path / "run"
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "1",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--val-every", "1",
            "--val-fraction", "0.5",
        ]
    )
    ckpt = out / "checkpoints" / "v03_s1_latest.pt"
    assert ckpt.exists()
    rec = json.loads((out / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert set(rec) >= {"step", "loss", "dur"}
    assert np.isfinite(rec["dur"])


def test_stage1_to_stage2_inits_feature_stats_without_overwriting(tmp_path):
    manifest, _ = _make_manifest(tmp_path, 2)
    s1_out = tmp_path / "s1"
    s2_out = tmp_path / "s2"
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(s1_out),
            "--stage", "1",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--val-every", "100",
        ]
    )
    s1_ckpt = s1_out / "checkpoints" / "v03_s1_latest.pt"
    s1_sd = torch.load(s1_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    # Stage 1 leaves stats at defaults.
    assert torch.allclose(s1_sd["mcep_mean"], torch.zeros_like(s1_sd["mcep_mean"]))
    assert torch.allclose(s1_sd["mcep_std"], torch.ones_like(s1_sd["mcep_std"]))

    # Entering stage 2 from stage 1 initializes buffers from train_rows.
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(s2_out),
            "--stage", "2",
            "--steps", "2",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "2",
            "--log-every", "1",
            "--val-every", "100",
            "--resume", str(s1_ckpt),
        ]
    )
    s2_ckpt = s2_out / "checkpoints" / "v03_s2_latest.pt"
    s2_saved = torch.load(s2_ckpt, map_location="cpu", weights_only=False)
    s2_sd = s2_saved["model_state_dict"]
    assert not torch.allclose(s2_sd["mcep_mean"], torch.zeros_like(s2_sd["mcep_mean"]))
    assert not torch.allclose(s2_sd["mcep_std"], torch.ones_like(s2_sd["mcep_std"]))
    assert not torch.allclose(s2_sd["lf0_mean"], torch.tensor(5.0))
    assert not torch.allclose(s2_sd["lf0_std"], torch.tensor(0.35))

    # Overwrite with sentinel non-default stats and resume S2: must not be overwritten.
    sentinel_mean = torch.full_like(s2_sd["mcep_mean"], 7.0)
    sentinel_std = torch.full_like(s2_sd["mcep_std"], 2.0)
    s2_sd["mcep_mean"] = sentinel_mean.clone()
    s2_sd["mcep_std"] = sentinel_std.clone()
    s2_sd["lf0_mean"] = torch.tensor(6.0)
    s2_sd["lf0_std"] = torch.tensor(0.5)
    torch.save(s2_saved, s2_ckpt)

    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(s2_out),
            "--stage", "2",
            "--steps", "3",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "3",
            "--log-every", "1",
            "--val-every", "100",
            "--resume", str(s2_ckpt),
        ]
    )
    s2_resumed = torch.load(s2_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    assert torch.allclose(s2_resumed["mcep_mean"], sentinel_mean)
    assert torch.allclose(s2_resumed["mcep_std"], sentinel_std)
    assert torch.allclose(s2_resumed["lf0_mean"], torch.tensor(6.0))
    assert torch.allclose(s2_resumed["lf0_std"], torch.tensor(0.5))


def test_normalized_mcep_loss_balances_gradients(tmp_path):
    from training.config import TrainConfig

    _, rows = _make_manifest(tmp_path, 1)
    batch = build_batch(rows, crop_frames=8, rng=np.random.default_rng(0))
    b, t = batch["ids"].shape[0], batch["f_mask"].shape[1]
    mcep_std = torch.ones(48)
    mcep_std[0] = 2.2
    mcep_std[4:] = 0.1
    # Parameterize prediction in normalized units (matching predictor: out * mcep_std + mcep_mean).
    raw_pred = torch.zeros(b, t, 48, requires_grad=True)
    mcep_pred = raw_pred * mcep_std
    out = {
        "log_dur": torch.zeros(b, batch["ids"].shape[1]),
        "lf0": torch.zeros_like(batch["lf0"]),
        "voi": torch.zeros_like(batch["voi"]),
        "mcep": mcep_pred,
        "bap": torch.full_like(batch["bap"], 0.5),
        "latent": torch.zeros(b, t, 32),
        "energy": torch.zeros_like(batch["energy"]),
        "dec_spk": torch.zeros(b, 128),
    }
    cfg = TrainConfig(manifest=tmp_path / "m.jsonl", out_dir=tmp_path, stage=2)
    loss, _ = train_mod._loss_from_outputs(out, batch, cfg, mcep_std=mcep_std)
    loss.backward()
    grad_mag = raw_pred.grad.abs().mean(dim=(0, 1))
    # Normalized loss gives equal gradient magnitude to coeff 0 and coeffs 4..47.
    assert grad_mag[0].item() == pytest.approx(grad_mag[4:].mean().item(), rel=1e-4)


def test_resolve_amp():
    assert train_mod._resolve_amp("cpu", "none") == (False, None, "cpu", False)
    assert train_mod._resolve_amp("cuda", "none") == (False, None, "cuda", False)
    assert train_mod._resolve_amp("cpu", "fp16") == (False, None, "cpu", False)
    assert train_mod._resolve_amp("cpu", "bf16") == (True, torch.bfloat16, "cpu", False)
    assert train_mod._resolve_amp("cuda", "fp16") == (True, torch.float16, "cuda", True)
    assert train_mod._resolve_amp("cuda:0", "fp16") == (True, torch.float16, "cuda", True)
    assert train_mod._resolve_amp("cuda", "bf16") == (True, torch.bfloat16, "cuda", False)
    with pytest.raises(ValueError):
        train_mod._resolve_amp("cpu", "fp8")


def test_loss_from_outputs_casts_fp16_voi_safely(tmp_path):
    from training.config import TrainConfig

    _, rows = _make_manifest(tmp_path, 1)
    batch = build_batch(rows, crop_frames=8, rng=np.random.default_rng(0))
    b, t = batch["ids"].shape[0], batch["f_mask"].shape[1]
    out = {
        "log_dur": torch.zeros(b, batch["ids"].shape[1], dtype=torch.float16),
        "lf0": torch.zeros_like(batch["lf0"], dtype=torch.float16),
        "voi": torch.ones_like(batch["voi"], dtype=torch.float16),
        "mcep": torch.zeros_like(batch["mcep"], dtype=torch.float16),
        "bap": torch.full_like(batch["bap"], 0.5, dtype=torch.float16),
        "latent": torch.zeros(b, t, 32, dtype=torch.float16),
        "energy": torch.zeros_like(batch["energy"], dtype=torch.float16),
        "dec_spk": torch.zeros(b, 128, dtype=torch.float16),
    }
    cfg = TrainConfig(manifest=tmp_path / "m.jsonl", out_dir=tmp_path, stage=3)
    loss, parts = train_mod._loss_from_outputs(out, batch, cfg)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert np.isfinite(parts["voi"])


@pytest.mark.parametrize("amp", ["none", "fp16", "bf16"])
def test_train_amp_smoke_cpu(tmp_path, capsys, amp):
    manifest, _ = _make_manifest(tmp_path, 2)
    out = tmp_path / f"run_{amp}"
    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--val-every", "100",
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
    assert np.isfinite(rec["loss"])


def test_train_grad_scaler_order_mocked_cuda(tmp_path, monkeypatch):
    manifest, _ = _make_manifest(tmp_path, 2)
    out = tmp_path / "run_scaler"
    events: list[str] = []

    class _FakeScaler:
        def __init__(self, device_type, enabled=True):
            assert device_type == "cuda" and enabled is True
            events.append("init")

        def scale(self, loss):
            events.append("scale")
            return loss

        def unscale_(self, opt):
            events.append("unscale_")

        def step(self, opt):
            events.append("step")
            opt.step()

        def update(self):
            events.append("update")

    monkeypatch.setattr(
        train_mod,
        "_resolve_amp",
        lambda device, amp: (True, torch.float16, "cuda", True),
    )
    monkeypatch.setattr(torch.amp, "GradScaler", _FakeScaler)
    monkeypatch.setattr(torch.amp, "autocast", lambda **kwargs: train_mod.nullcontext())

    train_mod.main(
        [
            "--manifest", str(manifest),
            "--out-dir", str(out),
            "--stage", "3",
            "--steps", "1",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--log-every", "1",
            "--val-every", "100",
            "--device", "cpu",
            "--amp", "fp16",
        ]
    )
    assert events == ["init", "scale", "unscale_", "step", "update"]
