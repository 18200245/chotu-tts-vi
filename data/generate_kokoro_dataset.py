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


HEADER_NAMES = {"text", "sentence", "prompt"}


def read_text_csv(path: Path) -> list[str]:
    rows: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return []
        fields = [c.strip().lower() for c in first]
        header_idx = next((i for i, name in enumerate(fields) if name in HEADER_NAMES), None)
        if header_idx is not None:
            # First record is a header; use that column for every row.
            col = header_idx
        else:
            # No header: first record is a real sample, use its first column.
            col = 0
            t = (first[0] or "").strip() if first else ""
            if t:
                rows.append(t)
        for row in reader:
            if not row:
                continue
            t = (row[col] if col < len(row) else "").strip()
            if t:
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
    ap.add_argument("--voices", default=None,
                    help="Comma-separated voices; cycles per sample (overrides --voice)")
    ap.add_argument("--lang-code", default="a", help="Kokoro lang code (default: a)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke tests (0 = all)")
    ap.add_argument("--offset", type=int, default=0, help="Skip the first N texts (chunked runs)")
    ap.add_argument("--append", action="store_true",
                    help="Append to metadata.jsonl instead of overwriting (chunked runs)")
    ap.add_argument("--dry-run", action="store_true", help="Write metadata only (no Kokoro/audio). Useful for testing pipeline.")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    texts = read_text_csv(in_path)
    if args.offset:
        texts = texts[args.offset :]
    if args.limit and args.limit > 0:
        texts = texts[: args.limit]
    if not texts:
        raise SystemExit(f"No texts found in {in_path}")

    voices = [v.strip() for v in (args.voices or "").split(",") if v.strip()]

    dst = out_dir / "text.csv"
    if in_path.resolve() != dst.resolve():
        shutil.copy2(in_path, dst)

    pipe = None
    if not args.dry_run:
        pipe = _load_kokoro(args.voice, lang_code=args.lang_code)

    pbar = None
    if not args.dry_run:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=len(texts), desc="kokoro", unit="clip", dynamic_ncols=True)
        except Exception:  # tqdm is optional
            pbar = None

    meta_path = out_dir / "metadata.jsonl"
    with meta_path.open("a" if args.append else "w", encoding="utf-8") as mf:
        for i, text in enumerate(texts, start=1):
            sample_id = f"{args.offset + i:06d}"
            voice = voices[(i - 1) % len(voices)] if voices else args.voice
            if pbar is not None:
                pbar.set_postfix(completed=i - 1, queued=sample_id, remaining=len(texts) - i)

            if args.dry_run:
                row = {
                    "id": sample_id,
                    "text": text,
                    "voice": voice,
                    "lang_code": args.lang_code,
                    "speed": args.speed,
                    "wav": None,
                    "sample_rate": args.sample_rate,
                    "duration_s": None,
                    "phonemes": None,
                    "durations": None,
                    "pred_dur": None,
                    "dry_run": True,
                }
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[dry-run] {sample_id} {text[:60]}")
                continue

            # Kokoro yields chunks; collect audio and any alignment info.
            audio_parts: list[np.ndarray] = []
            phonemes_all: list[str] = []
            durs_all: list[Any] = []
            pred_dur_all: list[int] = []
            assert pipe is not None
            for out in pipe(text, voice=voice, speed=args.speed):
                # kokoro.KPipeline yields objects with .audio and often .phonemes / .tokens
                audio = getattr(out, "audio", None)
                if audio is not None:
                    a = np.asarray(audio, dtype=np.float32).reshape(-1)
                    audio_parts.append(a)
                ph = getattr(out, "phonemes", None)
                if ph:
                    phonemes_all.append(str(ph))
                # Raw per-phoneme durations in 600-sample frames (25 ms).
                pd = getattr(out, "pred_dur", None)
                if pd is not None:
                    pred_dur_all.extend(int(v) for v in pd.reshape(-1).tolist())
                # Kokoro sets start_ts/end_ts (seconds) per token on the
                # pipeline Result; that is the duration alignment we want.
                for t in getattr(out, "tokens", None) or []:
                    tok_ph = getattr(t, "phonemes", None)
                    if not tok_ph:
                        continue
                    start = getattr(t, "start_ts", None)
                    end = getattr(t, "end_ts", None)
                    dur = None
                    if start is not None and end is not None:
                        dur = round(float(end) - float(start), 6)
                    durs_all.append({
                        "text": getattr(t, "text", None),
                        "phonemes": tok_ph,
                        "dur": dur,
                        "start": start,
                        "end": end,
                    })

            if not audio_parts:
                print(f"[skip] {sample_id}: no audio generated")
                if pbar is not None:
                    pbar.update(1)
                continue
            audio = np.concatenate(audio_parts).astype(np.float32)
            wav_path = wav_dir / f"{sample_id}.wav"
            import soundfile as sf  # lazy: not needed for --dry-run

            sf.write(str(wav_path), audio, args.sample_rate)

            row = {
                "id": sample_id,
                "text": text,
                "voice": voice,
                "lang_code": args.lang_code,
                "speed": args.speed,
                "wav": str(wav_path.relative_to(out_dir)).replace("\\", "/"),
                "sample_rate": args.sample_rate,
                "duration_s": round(float(len(audio) / args.sample_rate), 6),
                "phonemes": " ".join(phonemes_all).strip() or None,
                "durations": durs_all or None,
                "pred_dur": pred_dur_all or None,
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[ok] {sample_id} {row['duration_s']:.2f}s {text[:60]}")
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()
    print(f"[done] metadata -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
