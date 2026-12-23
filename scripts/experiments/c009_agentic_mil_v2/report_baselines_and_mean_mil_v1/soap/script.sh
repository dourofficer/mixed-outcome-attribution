#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

SMOKE="${SMOKE:-0}"
STAGE="${STAGE:-all}"

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[exp16-soap] ERROR: Refusing to run heavy extraction/sweep on head node ccdsAAI." >&2
  exit 1
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/soap/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/soap"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"
DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"

if [ -f "$DONE_FILE" ] && [ "$STAGE" = "all" ]; then
  echo "[exp16-soap] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ "$STAGE" = "all" ] || [ "$STAGE" = "extract" ] || [ "$STAGE" = "eval" ] || [ "$STAGE" = "train" ]; then
  EXT_STAGE="all"
  if [ "$STAGE" = "eval" ]; then EXT_STAGE="eval"; fi
  if [ "$STAGE" = "train" ]; then EXT_STAGE="train"; fi
  uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.soap.extract \
    --config "$OUT_DIR/config.resolved.yaml" \
    --out "$OUT_DIR" \
    --stage "$EXT_STAGE" \
    $SMOKE_FLAG
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "sweep" ]; then
  uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.soap.sweep \
    --config "$OUT_DIR/config.resolved.yaml" \
    --out "$OUT_DIR" \
    --device cuda
fi

if [ "$STAGE" = "all" ]; then
  date -Iseconds > "$DONE_FILE"
fi
echo "[exp16-soap] SUCCESS -> $OUT_DIR"
