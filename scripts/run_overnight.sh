#!/usr/bin/env bash
# Overnight 3-stage Chotu-TTS training chain with a wall-clock budget per run.
#
# Default split (minutes): stage 1: 120, stage 2: 60, stage 3 (E2E): 360.
# Override with BUDGET_S1 / BUDGET_S2 / BUDGET_S3, and MANIFEST / OUT_DIR / PY.
#
# Usage:
#   MANIFEST=/path/manifest_with_feats.jsonl OUT_DIR=/path/runs/overnight \
#     nohup scripts/run_overnight.sh > /path/overnight.log 2>&1 &
#   tail -f /path/overnight.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
MANIFEST="${MANIFEST:?set MANIFEST to manifest_with_feats.jsonl}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/overnight}"
BUDGET_S1="${BUDGET_S1:-120}"
BUDGET_S2="${BUDGET_S2:-60}"
BUDGET_S3="${BUDGET_S3:-360}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUT_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$OUT_DIR/schedule.log"; }

COMMON=(
  --manifest "$MANIFEST" --device cpu --batch-size 1 --crop-frames 48
  --lr-schedule cosine --warmup-steps 100 --weight-decay 0.01
  --save-every 200 --log-every 10 --val-every 200
)
E2E=(
  --manifest "$MANIFEST" --device cpu --batch-size 1 --crop-frames 32
  --lr-schedule cosine --warmup-steps 50 --weight-decay 0.01
  --save-every 100 --log-every 10 --disc-size small --eval-every 200
  --eval-wss --eval-utmos --w-wss 2.0 --wss-every 4 --w-utmos 1.0 --utmos-every 4
)

log "stage 1 (duration path) budget ${BUDGET_S1}m"
"$PY" -u "$ROOT/training/train.py" "${COMMON[@]}" \
  --stage 1 --out-dir "$OUT_DIR/s1" --steps 1000000 --max-minutes "$BUDGET_S1"

log "stage 2 (decoder path, from s1) budget ${BUDGET_S2}m"
"$PY" -u "$ROOT/training/train.py" "${COMMON[@]}" \
  --stage 2 --out-dir "$OUT_DIR/s2" --steps 1000000 --max-minutes "$BUDGET_S2" \
  --resume "$OUT_DIR/s1/checkpoints/v03_s1_latest.pt"

log "stage 3 (E2E, from s2) budget ${BUDGET_S3}m"
"$PY" -u "$ROOT/training/train_vocoder.py" "${E2E[@]}" \
  --stage 3 --out-dir "$OUT_DIR/s3" --steps 1000000 --max-minutes "$BUDGET_S3" \
  --init-predictor "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt"

log "done; checkpoints under $OUT_DIR"
