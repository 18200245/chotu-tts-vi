"""Extract 80 Hz acoustic features for Chotu-TTS v0.3 training data.

Input:  manifest.jsonl from build_manifest.py (rows with text, audio_path, voice,
        and optionally durations from Kokoro alignment).
Output: <out-dir>/feats/<id>.npz  +  <out-dir>/manifest_with_feats.jsonl

Each npz matches the training contract (see training/README.md):
    ids int64 [P], spk_id int, durs int64 [P],
    mcep f32 [T,48], bap f32 [T,5], log_f0 f32 [T], voicing f32 [T], energy f32 [T]

Usage:
    python data/extract_features.py --manifest out/manifest.jsonl --out-dir out/feats
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from features import FS, HOP_80HZ, compute_log_energy_80hz, extract_80hz_features, n_frames_80hz

VOICES = [
    "af_heart", "af_bella", "af_nicole", "am_adam",
    "am_fenrir", "am_michael", "bf_emma", "bm_lewis",
]


def _read_wav(path: str | Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != FS:
        raise ValueError(f"{path}: sample rate {sr} != {FS}")
    return np.asarray(wav, dtype=np.float32)


def _durations_to_frames(row: dict, t80: int, n_ids: int) -> np.ndarray:
    """Convert Kokoro durations to 80 Hz integer frames summing to t80.

    Prefers `pred_dur` (raw per-phoneme durations in 600-sample / 25 ms
    frames, exact model timing) over word-level `durations` (start/end seconds).
    """
    pred_dur = row.get("pred_dur") or []
    if pred_dur:
        secs = [max(float(v), 1.0) * 0.025 for v in pred_dur]
    else:
        durs = row.get("durations") or []
        secs = [float(d["dur"]) for d in durs if isinstance(d, dict) and d.get("dur") is not None]
    if len(secs) == 0:
        # Uniform split fallback.
        base = np.full(n_ids, t80 // max(n_ids, 1), dtype=np.int64)
        base[: t80 - int(base.sum())] += 1
        return base
    if len(secs) != n_ids:
        # Align by resampling the duration list to the id count.
        secs = np.interp(
            np.linspace(0, len(secs) - 1, n_ids), np.arange(len(secs)), secs
        ).tolist()
    if n_ids > t80:
        raise ValueError(f"More phoneme ids ({n_ids}) than 80 Hz frames ({t80}).")
    frames = np.maximum(1, np.round(np.asarray(secs) * 80.0).astype(np.int64))
    # Reconcile to the actual audio length (duration sources may be approximate).
    if int(frames.sum()) != t80:
        frames = np.maximum(1, np.round(frames * (t80 / max(int(frames.sum()), 1))).astype(np.int64))
    diff = t80 - int(frames.sum())
    # Distribute rounding drift on the longest segments.
    order = np.argsort(frames)[::-1]
    i = 0
    while diff != 0 and len(order):
        idx = order[i % len(order)]
        if diff > 0:
            frames[idx] += 1
            diff -= 1
        elif frames[idx] > 1:
            frames[idx] -= 1
            diff += 1
        i += 1
        if i > 10 * len(order):
            break
    return frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract 80 Hz features from a v0.3 manifest")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab", default=None, help="vocab.json (defaults to cli.config v0.3)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    from chotu_tts.cli.hub import get_vocab_path
    from chotu_tts.cli.textnorm import text_to_phoneme_ids

    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    feats_dir = out_dir / "feats"
    feats_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"Empty manifest: {manifest}")

    # Paths in the manifest are relative to the manifest's directory (the
    # pipeline output dir), not to the current working directory.
    manifest_dir = manifest.resolve().parent
    for row in rows:
        audio_path = row.get("audio_path")
        if audio_path:
            p = Path(audio_path)
            if not p.is_absolute():
                row["audio_path"] = str(manifest_dir / p)

    vocab_path = Path(args.vocab) if args.vocab else get_vocab_path()
    prepared = []
    for row in rows:
        if not row.get("audio_path"):
            print(f"[skip] {row.get('id')}: no audio_path (dry-run row)")
            continue
        voice = row.get("voice") or "af_bella"
        spk_id = VOICES.index(voice) if voice in VOICES else 0
        ids = np.asarray(text_to_phoneme_ids(row["text"], vocab_path, voice), dtype=np.int64)
        wav = _read_wav(row["audio_path"])
        t80 = n_frames_80hz(len(wav))
        durs = _durations_to_frames(row, t80, len(ids))
        if int(durs.sum()) != t80:
            raise ValueError(f"{row.get('id')}: durations sum {int(durs.sum())} != frames {t80}")
        prepared.append((row, voice, spk_id, ids, wav, t80, durs))

    if not prepared:
        raise SystemExit(
            f"No rows with audio in {manifest} (all rows were skipped). "
            "Run the pipeline without --dry-run first."
        )

    # Energy normalization stats over the whole set.
    energies = [compute_log_energy_80hz(p[4], p[5]) for p in prepared]
    all_e = np.concatenate(energies).astype(np.float64)
    e_mean = float(all_e.mean())
    e_std = float(max(all_e.std(), 1e-4))

    out_rows = []
    for (row, voice, spk_id, ids, wav, t80, durs), le in zip(prepared, energies):
        feats = extract_80hz_features(wav, t80)
        energy = ((le - e_mean) / e_std).astype(np.float32)
        for name, arr in (("mcep", feats["mcep"]), ("bap", feats["bap"]), ("log_f0", feats["log_f0"]),
                          ("voicing", feats["voicing"]), ("energy", energy)):
            if arr.shape[0] != t80:
                raise ValueError(f"{row.get('id')}: {name} len {arr.shape[0]} != {t80}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{row.get('id')}: {name} has NaN/Inf")

        feat_path = feats_dir / f"{row.get('id', 'clip')}.npz"
        np.savez_compressed(
            feat_path,
            ids=ids,
            spk_id=np.int64(spk_id),
            durs=durs,
            mcep=feats["mcep"],
            bap=feats["bap"],
            log_f0=feats["log_f0"],
            voicing=feats["voicing"],
            energy=energy,
        )
        rec = dict(row)
        rec["feat_path"] = str(feat_path)
        rec["spk_id"] = spk_id
        rec["n_frames"] = t80
        out_rows.append(rec)
        print(f"[ok] {row.get('id')} voice={voice} frames={t80} tokens={len(ids)}")

    out_manifest = out_dir / "manifest_with_feats.jsonl"
    out_manifest.write_text(
        "\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8"
    )
    meta = {
        "energy_norm": {"mean": e_mean, "std": e_std,
                        "formula": "z-scored log(rms(win=600, hop=300) + 1e-4)"},
        "n_clips": len(out_rows),
        "sample_rate": FS,
        "hop_samples": HOP_80HZ,
        "frame_rate_hz": 80,
    }
    (out_dir / "features_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {len(out_rows)} clips -> {out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
