from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def _write_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _tone(seconds: float = 1.0, f: float = 140.0, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_extract_80hz_features_shapes():
    sys.path.insert(0, str(DATA))
    try:
        from features import compute_log_energy_80hz, extract_80hz_features, n_frames_80hz

        wav = _tone(0.5)
        t80 = n_frames_80hz(len(wav))
        feats = extract_80hz_features(wav, t80)
        assert feats["mcep"].shape == (t80, 48)
        assert feats["bap"].shape == (t80, 5)
        assert feats["log_f0"].shape == (t80,)
        assert feats["voicing"].shape == (t80,)
        for v in feats.values():
            assert np.isfinite(v).all()
        le = compute_log_energy_80hz(wav, t80)
        assert le.shape == (t80,)
        assert np.isfinite(le).all()
    finally:
        sys.path.pop(0)


def test_features_deterministic():
    sys.path.insert(0, str(DATA))
    try:
        from features import extract_80hz_features, n_frames_80hz

        wav = _tone(0.3)
        t80 = n_frames_80hz(len(wav))
        a = extract_80hz_features(wav, t80)
        b = extract_80hz_features(wav, t80)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    finally:
        sys.path.pop(0)


def test_durations_to_frames_scales_to_audio():
    sys.path.insert(0, str(DATA))
    try:
        from extract_features import _durations_to_frames

        d = _durations_to_frames(
            {"durations": [{"dur": 0.2}, {"dur": 0.3}, {"dur": 0.5}]}, t80=80, n_ids=3
        )
        assert int(d.sum()) == 80
        assert (d >= 1).all()

        # No durations -> uniform split still sums exactly.
        u = _durations_to_frames({}, t80=80, n_ids=5)
        assert int(u.sum()) == 80

        # pred_dur (600-sample frames) is preferred and still reconciles to t80.
        p = _durations_to_frames({"pred_dur": [4, 4, 8]}, t80=80, n_ids=3)
        assert int(p.sum()) == 80
        assert (p >= 1).all()
    finally:
        sys.path.pop(0)


def test_extract_features_cli(tmp_path):
    wav_path = tmp_path / "a.wav"
    _write_wav(wav_path, _tone(1.0))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "000001",
                "text": "Hello world.",
                "voice": "af_bella",
                "audio_path": str(wav_path),
                "durations": [{"dur": 0.2}, {"dur": 0.3}, {"dur": 0.5}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "feats"
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

    npz = out / "feats" / "000001.npz"
    assert npz.exists()
    with np.load(npz) as z:
        for key in ("ids", "spk_id", "durs", "mcep", "bap", "log_f0", "voicing", "energy"):
            assert key in z
        t = z["mcep"].shape[0]
        assert z["durs"].sum() == t
        assert z["energy"].shape == (t,)
        assert np.isfinite(z["mcep"]).all()

    rows = [json.loads(line) for line in (out / "manifest_with_feats.jsonl").read_text().splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["feat_path"].endswith("000001.npz")
    assert (out / "features_meta.json").exists()


def test_extract_features_resolves_relative_audio_path(tmp_path):
    # Manifest paths are relative to the manifest directory, not the CWD.
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _write_wav(wav_dir / "a.wav", _tone(0.5))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "text": "Hello.", "voice": "af_bella", "audio_path": "wavs/a.wav"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "feats"
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (out / "feats" / "a.npz").exists()


def test_extract_features_no_audio_manifest_fails_clearly(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "x", "text": "hi", "audio_path": None, "dry_run": True}) + "\n",
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(tmp_path / "o")],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "No rows with audio" in r.stderr
