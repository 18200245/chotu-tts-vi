#!/usr/bin/env bash
# Short 4-stage training run (default 50 steps per stage) with one combined log.
# Usage: MANIFEST=/path/manifest_with_feats.jsonl OUT_DIR=/path/runs/short scripts/run_short.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:?set MANIFEST to manifest_with_feats.jsonl}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/short}"
STEPS="${STEPS:-50}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/all.log"

run() { echo "=== $(date '+%H:%M:%S') $1" | tee -a "$LOG"; shift; "$@" 2>&1 | tee -a "$LOG"; }

P=(--manifest "$MANIFEST" --batch-size 1 --lr-schedule cosine --weight-decay 0.01 --log-every 5 --save-every 25)
V=(--manifest "$MANIFEST" --batch-size 1 --lr-schedule cosine --weight-decay 0.01 --log-every 5 --save-every 25 --disc-size small)

run "stage 1" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s1" --stage 1 --crop-frames 48 --warmup-steps 10 --steps "$STEPS" --val-every 25
run "stage 2" "$PY" -u "$ROOT/training/train_vocoder.py" "${V[@]}" --out-dir "$OUT_DIR/s2" --stage 2 --crop-frames 16 --warmup-steps 5 --steps "$STEPS"
run "stage 3" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s3" --stage 3 --crop-frames 32 --warmup-steps 5 --steps "$STEPS" --val-every 25
run "stage 4" "$PY" -u "$ROOT/training/train_vocoder.py" "${V[@]}" --out-dir "$OUT_DIR/s4" --stage 4 --crop-frames 16 --warmup-steps 5 --steps "$STEPS" --init-ckpt "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" --init-predictor "$OUT_DIR/s3/checkpoints/v03_s3_latest.pt"

echo "=== done: $OUT_DIR" | tee -a "$LOG"
