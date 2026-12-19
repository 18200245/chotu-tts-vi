#!/usr/bin/env bash
# Overnight 4-stage Chotu-TTS training chain with a wall-clock budget per run.
#
# Default split (minutes): stage 1: 120, stage 2: 60, stage 3: 60,
# stage 4: 60, stage 4 continuation: 300.
# Override with BUDGET_S1 / BUDGET_S2 / BUDGET_S3 / BUDGET_S4 / BUDGET_S4B,
# and MANIFEST / OUT_DIR / PY.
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
BUDGET_S3="${BUDGET_S3:-60}"
BUDGET_S4="${BUDGET_S4:-60}"
BUDGET_S4B="${BUDGET_S4B:-300}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUT_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$OUT_DIR/schedule.log"; }

COMMON=(
  --manifest "$MANIFEST" --device cpu --batch-size 1 --crop-frames 48
  --lr-schedule cosine --warmup-steps 100 --weight-decay 0.01
  --save-every 200 --log-every 10 --val-every 200
)
VOC_COMMON=(
  --manifest "$MANIFEST" --device cpu --batch-size 1 --crop-frames 32
  --lr-schedule cosine --warmup-steps 50 --weight-decay 0.01
  --save-every 100 --log-every 10 --disc-size small
)

log "stage 1 (duration path) budget ${BUDGET_S1}m"
"$PY" -u "$ROOT/training/train.py" "${COMMON[@]}" \
  --stage 1 --out-dir "$OUT_DIR/s1" --steps 1000000 --max-minutes "$BUDGET_S1"

log "stage 2 (decoder path, from s1) budget ${BUDGET_S2}m"
"$PY" -u "$ROOT/training/train.py" "${COMMON[@]}" \
  --stage 2 --out-dir "$OUT_DIR/s2" --steps 1000000 --max-minutes "$BUDGET_S2" \
  --resume "$OUT_DIR/s1/checkpoints/v03_s1_latest.pt"

log "stage 3 (full vocoder + WSS + UTMOS) budget ${BUDGET_S3}m"
"$PY" -u "$ROOT/training/train_vocoder.py" "${VOC_COMMON[@]}" \
  --stage 3 --out-dir "$OUT_DIR/s3" --steps 1000000 --max-minutes "$BUDGET_S3" \
  --w-wss 1.0 --w-utmos 1.0

log "stage 4 (E2E, from s2 predictor + s3 vocoder) budget ${BUDGET_S4}m"
"$PY" -u "$ROOT/training/train_vocoder.py" "${VOC_COMMON[@]}" \
  --stage 4 --out-dir "$OUT_DIR/s4" --steps 1000000 --max-minutes "$BUDGET_S4" \
  --init-ckpt "$OUT_DIR/s3/checkpoints/v03_s3_latest.pt" \
  --init-predictor "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" \
  --w-wss 1.0 --w-utmos 1.0

log "stage 4 continued budget ${BUDGET_S4B}m"
"$PY" -u "$ROOT/training/train_vocoder.py" "${VOC_COMMON[@]}" \
  --stage 4 --out-dir "$OUT_DIR/s4" --steps 1000000 --max-minutes "$BUDGET_S4B" \
  --resume "$OUT_DIR/s4/checkpoints/v03_s4_latest.pt" \
  --w-wss 1.0 --w-utmos 1.0

log "done; checkpoints under $OUT_DIR"
