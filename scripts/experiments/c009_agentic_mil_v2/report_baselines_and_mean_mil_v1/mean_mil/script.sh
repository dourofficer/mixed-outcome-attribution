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
ARM_NAME="${ARM_NAME:-all}"
EVAL_ONLY="${EVAL_ONLY:-0}"

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[mean_mil] ERROR: Refusing to run directly on head node ccdsAAI." >&2
  exit 1
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"

if [ "$EVAL_ONLY" = "1" ]; then
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
  uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.mean_mil.run \
    --config "$OUT_DIR/config.resolved.yaml" \
    --out "$OUT_DIR" \
    --eval-only $SMOKE_FLAG
  if [ "$SMOKE" = "0" ]; then
    date -Iseconds > "$OUT_DIR/.done"
  fi
  exit 0
fi

if [ "$ARM_NAME" != "all" ]; then
  DONE_FILE="$OUT_DIR/$ARM_NAME/.done"
  FAIL_FILE="$OUT_DIR/$ARM_NAME/.failed"
else
  DONE_FILE="$OUT_DIR/.done"
  FAIL_FILE="$OUT_DIR/.failed"
fi

if [ -f "$DONE_FILE" ]; then
  echo "[mean_mil] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
mkdir -p "$(dirname "$FAIL_FILE")"
rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

TMP_DIR="$OUT_DIR/.tmp_cfg_$$"
mkdir -p "$TMP_DIR"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$TMP_DIR"
RESOLVED="$TMP_DIR/config.resolved.yaml"
cp -f "$RESOLVED" "$OUT_DIR/.config.resolved.yaml.$$"
mv -f "$OUT_DIR/.config.resolved.yaml.$$" "$OUT_DIR/config.resolved.yaml"

uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.mean_mil.run \
  --config "$RESOLVED" \
  --out "$OUT_DIR" \
  --arm "$ARM_NAME" \
  $SMOKE_FLAG

rm -rf "$TMP_DIR"
if [ "$ARM_NAME" = "all" ]; then
  date -Iseconds > "$OUT_DIR/.done"
fi
echo "=== [mean_mil] COMPLETE (arm=$ARM_NAME, smoke=$SMOKE) -> $OUT_DIR ==="
