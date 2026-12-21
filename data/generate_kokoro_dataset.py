"""Generate v0.3 training data from a text-only CSV using Kokoro TTS.

Input CSV format (text-only):
    text
    "Hello world."
    "Another sentence."

Also accepted: a CSV with no header (first column is text), or a column named `text`/`sentence`/`prompt`.

Outputs (out_dir):
    wavs/<id>.wav
    metadata.jsonl   (one row per sample: id,text,voice,wav,duration_s,phonemes,durations,pred_dur)
    text.csv         (copy of input for traceability)

Notes:
- Requires Kokoro TTS installed in the environment.
- Durations come from Kokoro itself: raw `pred_dur` (per phoneme, 25 ms frames)
  plus word-level `start_ts`/`end_ts` seconds when available.
- `--workers N` runs N Kokoro processes in parallel (each loads its own model
  copy), which keeps a GPU busier than the sequential pipeline.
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


_DEFAULT_LOAD_KOKORO = _load_kokoro


def _synthesize(
    pipe,
    text: str,
    voice: str,
    speed: float,
    sample_rate: int,
    lang_code: str,
    out_dir: Path,
    sample_id: str,
) -> dict[str, Any] | None:
    """Generate one clip; writes the wav and returns its metadata row."""
    audio_parts: list[np.ndarray] = []
    phonemes_all: list[str] = []
    durs_all: list[Any] = []
    pred_dur_all: list[int] = []

    for out in pipe(text, voice=voice, speed=speed):
        audio = getattr(out, "audio", None)
        if audio is not None:
            audio_parts.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        ph = getattr(out, "phonemes", None)
        if ph:
            phonemes_all.append(str(ph))
        # Raw per-phoneme durations in 600-sample frames (25 ms).
        pd = getattr(out, "pred_dur", None)
        if pd is not None:
            pred_dur_all.extend(int(v) for v in pd.reshape(-1).tolist())
        # Kokoro sets start_ts/end_ts (seconds) per token on the Result.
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
        return None
    audio = np.concatenate(audio_parts).astype(np.float32)
    wav_dir = out_dir / "wavs"
    wav_path = wav_dir / f"{sample_id}.wav"
    import soundfile as sf  # lazy: not needed for --dry-run

    sf.write(str(wav_path), audio, sample_rate)
    return {
        "id": sample_id,
        "text": text,
        "voice": voice,
        "lang_code": lang_code,
        "speed": speed,
        "wav": str(wav_path.relative_to(out_dir)).replace("\\", "/"),
        "sample_rate": sample_rate,
        "duration_s": round(float(len(audio) / sample_rate), 6),
        "phonemes": " ".join(phonemes_all).strip() or None,
        "durations": durs_all or None,
        "pred_dur": pred_dur_all or None,
    }


# --------------------------------------------------------------------------- #
# Parallel generation: one Kokoro model per worker process.
# --------------------------------------------------------------------------- #
_WORKER: dict[str, Any] = {}


def _worker_init(
    voice: str, lang_code: str, out_dir: str, sample_rate: int, speed: float, offset: int
) -> None:
    import torch

    torch.set_num_threads(1)
    _WORKER.update(
        pipe=_load_kokoro(voice, lang_code=lang_code),
        out_dir=Path(out_dir),
        sample_rate=sample_rate,
        speed=speed,
        offset=offset,
        lang_code=lang_code,
    )


def _worker_generate(job: tuple[int, str, str]) -> dict[str, Any] | None:
    i, text, voice = job
    return _synthesize(
        _WORKER["pipe"],
        text,
        voice,
        _WORKER["speed"],
        _WORKER["sample_rate"],
        _WORKER["lang_code"],
        _WORKER["out_dir"],
        f"{_WORKER['offset'] + i:06d}",
    )


def _make_pbar(total: int):
    try:
        from tqdm.auto import tqdm

        return tqdm(total=total, desc="kokoro", unit="clip", dynamic_ncols=True)
    except Exception:  # tqdm is optional
        return None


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
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel Kokoro worker processes (each loads its own model copy)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="True batch size per model load")
    ap.add_argument("--device", default="auto",
                    help="Device spec: auto, cpu, cuda, cuda:0,cuda:1, or cpu,cuda:0")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                    help="Inference dtype (fp16 falls back to fp32 on CPU)")
    ap.add_argument("--io-workers", type=int, default=2,
                    help="Background threads for async WAV writes")
    ap.add_argument("--kokoro-repo", default=None,
                    help="Optional Hugging Face repo ID for custom Kokoro weights (e.g. xkore2908/ngoc_huyen_new)")
    ap.add_argument("--kokoro-model", default=None,
                    help="Local path or filename in --kokoro-repo for Kokoro .pth weights")
    ap.add_argument("--kokoro-config", default=None,
                    help="Local path or filename in --kokoro-repo for Kokoro config.json")
    ap.add_argument("--voicepack", default=None,
                    help="Local path, directory, or filename in --kokoro-repo for .pt voicepack")
    ap.add_argument("--dry-run", action="store_true", help="Write metadata only (no Kokoro/audio). Useful for testing pipeline.")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wavs").mkdir(parents=True, exist_ok=True)

    texts = read_text_csv(in_path)
    if args.offset:
        texts = texts[args.offset :]
    if args.limit and args.limit > 0:
        texts = texts[: args.limit]
    if not texts:
        raise SystemExit(f"No texts found in {in_path}")

    voices = [v.strip() for v in (args.voices or "").split(",") if v.strip()]
    voice_for = lambda i: voices[(i - 1) % len(voices)] if voices else args.voice  # noqa: E731

    dst = out_dir / "text.csv"
    if in_path.resolve() != dst.resolve():
        shutil.copy2(in_path, dst)

    pbar = None if args.dry_run else _make_pbar(len(texts))
    meta_path = out_dir / "metadata.jsonl"
    mode = "a" if args.append else "w"

    if args.dry_run:
        with meta_path.open(mode, encoding="utf-8") as mf:
            for i, text in enumerate(texts, start=1):
                sample_id = f"{args.offset + i:06d}"
                voice = voice_for(i)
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
    elif _load_kokoro is _DEFAULT_LOAD_KOKORO:
        try:
            from data.kokoro_batch import parse_devices, run_batched_generation
        except ImportError:
            from kokoro_batch import parse_devices, run_batched_generation

        jobs = [(i, text, voice_for(i)) for i, text in enumerate(texts, start=1)]
        devices = parse_devices(args.device)
        completed = 0

        with meta_path.open(mode, encoding="utf-8") as mf:
            def _on_row(row: dict[str, Any]) -> None:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")

            def _on_progress(n: int) -> None:
                nonlocal completed
                completed += n
                if pbar is not None:
                    pbar.update(n)
                    pbar.set_postfix(completed=completed, remaining=max(0, len(jobs) - completed))

            run_batched_generation(
                jobs,
                out_dir=out_dir,
                lang_code=args.lang_code,
                sample_rate=args.sample_rate,
                speed=args.speed,
                offset=args.offset,
                batch_size=args.batch_size,
                devices=devices,
                dtype=args.dtype,
                io_workers=args.io_workers,
                workers=args.workers,
                repo_id=args.kokoro_repo,
                model_path=args.kokoro_model,
                config_path=args.kokoro_config,
                voicepack=args.voicepack,
                on_progress=_on_progress,
                on_row=_on_row,
            )
    elif args.workers > 1:
        import multiprocessing as mp

        jobs = [(i, text, voice_for(i)) for i, text in enumerate(texts, start=1)]
        with meta_path.open(mode, encoding="utf-8") as mf, mp.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=(
                args.voice,
                args.lang_code,
                str(out_dir.resolve()),
                args.sample_rate,
                args.speed,
                args.offset,
            ),
        ) as pool:
            for i, row in enumerate(pool.imap(_worker_generate, jobs), start=1):
                if row is not None:
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                if pbar is not None:
                    lo, hi = i + 1, min(i + args.workers, len(jobs))
                    pbar.set_postfix(completed=i, queued=f"{lo}-{hi}", remaining=len(jobs) - i)
                    pbar.update(1)
    else:
        pipe = _load_kokoro(args.voice, lang_code=args.lang_code)
        with meta_path.open(mode, encoding="utf-8") as mf:
            for i, text in enumerate(texts, start=1):
                sample_id = f"{args.offset + i:06d}"
                voice = voice_for(i)
                if pbar is not None:
                    pbar.set_postfix(completed=i - 1, queued=sample_id, remaining=len(texts) - i)

                row = _synthesize(
                    pipe, text, voice, args.speed, args.sample_rate,
                    args.lang_code, out_dir, sample_id,
                )
                if row is None:
                    print(f"[skip] {sample_id}: no audio generated")
                else:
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
