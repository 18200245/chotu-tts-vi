"""Normalize/inspect duration alignments extracted from Kokoro outputs.

v0.3 note: durations were extracted from Kokoro model outputs. This script reads
metadata.jsonl (with `durations`/`phonemes` when present) and writes a cleaned
alignment.jsonl for inspection.

Usage:
  python data/align_kokoro_durations.py --meta out/metadata.jsonl --out out/alignment.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="Input metadata.jsonl")
    ap.add_argument("--out", required=True, help="Output alignment.jsonl")
    args = ap.parse_args(argv)

    meta_path = Path(args.meta)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    n_with_dur = 0
    with meta_path.open("r", encoding="utf-8") as inp, out_path.open("w", encoding="utf-8") as out:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            durs = row.get("durations")
            if durs:
                n_with_dur += 1
            rec = {
                "id": row["id"],
                "text": row["text"],
                "audio_path": row.get("wav"),
                "dry_run": bool(row.get("dry_run", not row.get("wav"))),
                "phonemes": row.get("phonemes"),
                "durations": durs,
                "pred_dur": row.get("pred_dur"),
                "duration_s": row.get("duration_s"),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[ok] wrote {n} rows ({n_with_dur} with durations) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
