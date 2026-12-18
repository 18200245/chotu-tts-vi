"""Generate v0.3 training data from a text-only CSV using Kokoro TTS.

Input CSV format (text-only):
    text
    "Hello world."
    "Another sentence."

Also accepted: a CSV with no header (first column is text), or a column named `text`/`sentence`/`prompt`.

Outputs (out_dir):
    wavs/<id>.wav
    metadata.jsonl   (one row per sample: id,text,voice,wav,duration_s,phonemes?,durations?)
    text.csv         (copy of input for traceability)

Notes:
- Requires Kokoro TTS installed in the environment.
- This script captures duration/alignment info when available from Kokoro outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def read_text_csv(path: Path) -> list[str]:
    rows: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        # Try dict-style first.
        sample = f.read(4096)
        f.seek(0)
        has_header = any(h in sample.lower() for h in ["text", "sentence", "prompt"])
        if has_header:
            reader = csv.DictReader(f)
            field = None
            for cand in ["text", "sentence", "prompt"]:
                if reader.fieldnames and cand in [h.strip().lower() for h in reader.fieldnames]:
                    # map actual name
                    for h in reader.fieldnames:
                        if h.strip().lower() == cand:
                            field = h
                            break
                if field:
                    break
            if field is None:
                # fallback: first column
                field = reader.fieldnames[0] if reader.fieldnames else None
            if field is None:
                return []
            for row in reader:
                t = (row.get(field) or "").strip()
                if t:
                    rows.append(t)
        else:
            f.seek(0)
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                t = (row[0] or "").strip()
                if not t or t.lower() in {"text", "sentence", "prompt"}:
                    continue
                rows.append(t)
    return rows


def _load_kokoro(voice: str, lang_code: str = "a"):
    try:
        from kokoro import KPipeline  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Kokoro is required for data generation. Install kokoro and its dependencies first."
        ) from e
    return KPipeline(lang_code=lang_code)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate dataset audio from text.csv using Kokoro TTS")
    ap.add_argument("--input", required=True, help="Path to text.csv (text-only)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice name")
    ap.add_argument("--lang-code", default="a", help="Kokoro lang code (default: a)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke tests (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="Write metadata only (no Kokoro/audio). Useful for testing pipeline.")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    texts = read_text_csv(in_path)
    if args.limit and args.limit > 0:
        texts = texts[: args.limit]
    if not texts:
        raise SystemExit(f"No texts found in {in_path}")

    shutil.copy2(in_path, out_dir / "text.csv")

    pipe = None
    if not args.dry_run:
        pipe = _load_kokoro(args.voice, lang_code=args.lang_code)

    meta_path = out_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as mf:
        for i, text in enumerate(texts, start=1):
            sample_id = f"{i:06d}"

            if args.dry_run:
                row = {
                    "id": sample_id,
                    "text": text,
                    "voice": args.voice,
                    "lang_code": args.lang_code,
                    "speed": args.speed,
                    "wav": f"wavs/{sample_id}.wav",
                    "sample_rate": args.sample_rate,
                    "duration_s": None,
                    "phonemes": None,
                    "durations": None,
                    "dry_run": True,
                }
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[dry-run] {sample_id} {text[:60]}")
                continue

            # Kokoro yields chunks; collect audio and any alignment info.
            audio_parts: list[np.ndarray] = []
            phonemes_all: list[str] = []
            durs_all: list[Any] = []
            assert pipe is not None
            for out in pipe(text, voice=args.voice, speed=args.speed):
                # kokoro.KPipeline yields objects with .audio and often .phonemes / .tokens
                audio = getattr(out, "audio", None)
                if audio is not None:
                    a = np.asarray(audio, dtype=np.float32).reshape(-1)
                    audio_parts.append(a)
                ph = getattr(out, "phonemes", None)
                if ph:
                    phonemes_all.append(str(ph))
                toks = getattr(out, "tokens", None)
                if toks:
                    # Best-effort: capture token duration info if present.
                    for t in toks:
                        if hasattr(t, "dur") or hasattr(t, "duration"):
                            durs_all.append({
                                "text": getattr(t, "text", None),
                                "phonemes": getattr(t, "phonemes", None),
                                "dur": getattr(t, "dur", getattr(t, "duration", None)),
                            })

            if not audio_parts:
                print(f"[skip] {sample_id}: no audio generated")
                continue
            audio = np.concatenate(audio_parts).astype(np.float32)
            wav_path = wav_dir / f"{sample_id}.wav"
            sf.write(str(wav_path), audio, args.sample_rate)

            row = {
                "id": sample_id,
                "text": text,
                "voice": args.voice,
                "lang_code": args.lang_code,
                "speed": args.speed,
                "wav": str(wav_path.relative_to(out_dir)).replace("\\", "/"),
                "sample_rate": args.sample_rate,
                "duration_s": round(float(len(audio) / args.sample_rate), 6),
                "phonemes": " ".join(phonemes_all).strip() or None,
                "durations": durs_all or None,
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[ok] {sample_id} {row['duration_s']:.2f}s {text[:60]}")

    print(f"[done] metadata -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
