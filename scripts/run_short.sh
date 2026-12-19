#!/usr/bin/env bash
# Short 4-stage training run (default 500 steps per stage) with one combined log.
# Usage: MANIFEST=/path/manifest_with_feats.jsonl OUT_DIR=/path/runs/short scripts/run_short.sh
# Override: STEPS, BATCH, CROP, VOC_BATCH, VOC_CROP, OMP_NUM_THREADS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:?set MANIFEST to manifest_with_feats.jsonl}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/short}"
STEPS="${STEPS:-500}"
BATCH="${BATCH:-2}"
CROP="${CROP:-128}"
VOC_BATCH="${VOC_BATCH:-$BATCH}"
VOC_CROP="${VOC_CROP:-$CROP}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/all.log"

run() { echo "=== $(date '+%H:%M:%S') $1" | tee -a "$LOG"; shift; "$@" 2>&1 | tee -a "$LOG"; }

P=(--manifest "$MANIFEST" --batch-size "$BATCH" --lr-schedule cosine --weight-decay 0.01 --log-every 25 --save-every 250)
V=(--manifest "$MANIFEST" --batch-size "$VOC_BATCH" --lr-schedule cosine --weight-decay 0.01 --log-every 25 --save-every 250 --disc-size small --eval-every 250 --eval-wss --eval-utmos)

run "stage 1" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s1" --stage 1 --crop-frames "$CROP" --warmup-steps 50 --steps "$STEPS" --val-every 250
run "stage 2" "$PY" -u "$ROOT/training/train_vocoder.py" "${V[@]}" --out-dir "$OUT_DIR/s2" --stage 2 --crop-frames "$VOC_CROP" --warmup-steps 25 --steps "$STEPS"
run "stage 3" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s3" --stage 3 --crop-frames "$CROP" --warmup-steps 25 --steps "$STEPS" --val-every 250 --eval-vocoder "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" --eval-wss --eval-utmos
run "stage 4" "$PY" -u "$ROOT/training/train_vocoder.py" "${V[@]}" --out-dir "$OUT_DIR/s4" --stage 4 --crop-frames "$VOC_CROP" --warmup-steps 25 --steps "$STEPS" --init-ckpt "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" --init-predictor "$OUT_DIR/s3/checkpoints/v03_s3_latest.pt"
run "samples" "$PY" -u "$ROOT/scripts/sample_checkpoints.py" --run-dir "$OUT_DIR"

echo "=== done: $OUT_DIR" | tee -a "$LOG"
