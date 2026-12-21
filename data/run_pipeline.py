"""Run the v0.3 data pipeline end-to-end.

Steps:
  1) generate_kokoro_dataset.py  (text.csv -> wavs + metadata.jsonl)
  2) align_kokoro_durations.py   (metadata.jsonl -> alignment.jsonl)
  3) build_manifest.py           (metadata.jsonl -> manifest.jsonl)

Feature extraction is separate (extract_features.py) because it depends on the
model/training feature format.

Usage:
  python data/run_pipeline.py --input data/text.example.csv --out-dir out_data --voice af_heart
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="text-only CSV")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--lang-code", default="a")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--kokoro-repo", default=None)
    ap.add_argument("--kokoro-model", default=None)
    ap.add_argument("--kokoro-config", default=None)
    ap.add_argument("--voicepack", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent
    py = sys.executable
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        py,
        str(root / "generate_kokoro_dataset.py"),
        "--input",
        args.input,
        "--out-dir",
        str(out),
        "--voice",
        args.voice,
        "--lang-code",
        args.lang_code,
        "--speed",
        str(args.speed),
        "--limit",
        str(args.limit),
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
    ]
    if args.kokoro_repo:
        cmd.extend(["--kokoro-repo", args.kokoro_repo])
    if args.kokoro_model:
        cmd.extend(["--kokoro-model", args.kokoro_model])
    if args.kokoro_config:
        cmd.extend(["--kokoro-config", args.kokoro_config])
    if args.voicepack:
        cmd.extend(["--voicepack", args.voicepack])
    if args.dry_run:
        cmd.append("--dry-run")
    run(cmd)
    run([py, str(root / "align_kokoro_durations.py"), "--meta", str(out / "metadata.jsonl"), "--out", str(out / "alignment.jsonl")])
    run([py, str(root / "build_manifest.py"), "--meta", str(out / "metadata.jsonl"), "--out", str(out / "manifest.jsonl")])
    print(f"[done] pipeline outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
