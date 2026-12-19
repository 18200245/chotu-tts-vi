#!/usr/bin/env bash
# 3-stage training run: duration path -> decoder path -> end-to-end.
# Usage: MANIFEST=/path/manifest_with_feats.jsonl OUT_DIR=/path/runs/short scripts/run_short.sh
# Override: STEPS, BATCH, CROP, E2E_BATCH, E2E_CROP, INIT_VOC, OMP_NUM_THREADS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:?set MANIFEST to manifest_with_feats.jsonl}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/short}"
STEPS="${STEPS:-500}"
BATCH="${BATCH:-2}"
CROP="${CROP:-128}"
E2E_BATCH="${E2E_BATCH:-2}"
E2E_CROP="${E2E_CROP:-64}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/all.log"

run() { echo "=== $(date '+%H:%M:%S') $1" | tee -a "$LOG"; shift; "$@" 2>&1 | tee -a "$LOG"; }

P=(--manifest "$MANIFEST" --batch-size "$BATCH" --lr-schedule cosine --weight-decay 0.01 --log-every 25 --save-every 250)
E=(--manifest "$MANIFEST" --batch-size "$E2E_BATCH" --lr-schedule cosine --weight-decay 0.01 --log-every 25 --save-every 250 --disc-size small --eval-every 250 --eval-wss --eval-utmos --w-wss 2.0 --wss-every 4 --w-utmos 1.0 --utmos-every 4)
INIT_VOC_ARGS=()
if [ -n "${INIT_VOC:-}" ]; then INIT_VOC_ARGS=(--init-ckpt "$INIT_VOC"); fi

run "stage 1 (duration path)" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s1" --stage 1 --crop-frames "$CROP" --warmup-steps 50 --steps "$STEPS" --val-every 250
# --steps is the TOTAL step count, so a resumed stage needs start + STEPS.
run "stage 2 (decoder path)" "$PY" -u "$ROOT/training/train.py" "${P[@]}" --out-dir "$OUT_DIR/s2" --stage 2 --crop-frames "$CROP" --warmup-steps 25 --steps "$((STEPS * 2))" --val-every 250 --resume "$OUT_DIR/s1/checkpoints/v03_s1_latest.pt"
run "stage 3 (E2E)" "$PY" -u "$ROOT/training/train_vocoder.py" "${E[@]}" "${INIT_VOC_ARGS[@]}" --out-dir "$OUT_DIR/s3" --stage 3 --crop-frames "$E2E_CROP" --warmup-steps 25 --steps "$STEPS" --init-predictor "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt"
run "samples" "$PY" -u "$ROOT/scripts/sample_checkpoints.py" --run-dir "$OUT_DIR"

echo "=== done: $OUT_DIR" | tee -a "$LOG"
