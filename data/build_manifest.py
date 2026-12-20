"""Build a train-ready manifest from metadata.jsonl produced by generate_kokoro_dataset.py.

Usage:
  python data/build_manifest.py --meta out/metadata.jsonl --out out/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="Input metadata.jsonl")
    ap.add_argument("--out", required=True, help="Output manifest.jsonl")
    args = ap.parse_args(argv)

    meta_path = Path(args.meta)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with meta_path.open("r", encoding="utf-8") as inp, out_path.open("w", encoding="utf-8") as out:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # Minimal train-ready fields. Dry-run rows have no audio.
            wav = row.get("wav")
            manifest = {
                "id": row["id"],
                "text": row["text"],
                "audio_path": wav,
                "dry_run": bool(row.get("dry_run", not wav)),
                "duration_s": row.get("duration_s"),
                "sample_rate": row.get("sample_rate", 24000),
                "voice": row.get("voice"),
                "phonemes": row.get("phonemes"),
                "durations": row.get("durations"),
                "pred_dur": row.get("pred_dur"),
            }
            out.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            n += 1
    print(f"[ok] wrote {n} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
