#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

SMOKE="${SMOKE:-0}"

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[stepfinder] ERROR: Refusing to run directly on head node ccdsAAI." >&2
  exit 1
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"
DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"

if [ -f "$DONE_FILE" ]; then
  echo "[stepfinder] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

TMP_DIR="$OUT_DIR/.tmp_cfg_$$"
mkdir -p "$TMP_DIR"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$TMP_DIR"
RESOLVED="$TMP_DIR/config.resolved.yaml"
cp -f "$RESOLVED" "$OUT_DIR/config.resolved.yaml"

uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.train_eval \
  --config "$RESOLVED" \
  --out "$OUT_DIR" \
  $SMOKE_FLAG

rm -rf "$TMP_DIR"
date -Iseconds > "$DONE_FILE"
echo "=== [stepfinder] COMPLETE (smoke=$SMOKE) -> $OUT_DIR ==="
