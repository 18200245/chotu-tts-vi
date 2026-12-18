"""Extract acoustic features for Chotu-TTS v0.3 training data.

This is a scaffold/contract script. v0.3 training feature extraction depends on
the exact training recipe (DSP features / alignment artifacts). Wire this step
to the chosen training stack when training code is added.

Usage:
  python scripts/data/extract_features.py --manifest out/manifest.jsonl --out-dir out/features
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest.jsonl")
    ap.add_argument("--out-dir", required=True, help="Output features directory")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "Feature extraction is intentionally left as a contract stub for now. "
        "Use generate/align/build steps for dataset prep; wire features to the v0.3 training stack next."
    )


if __name__ == "__main__":
    raise SystemExit(main())
