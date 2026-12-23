#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

ARM_NAME="${ARM_NAME:-cur5scale_last_prefbt025_s1}"
OUT_DIR="assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1"

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[cur5scale] ERROR: Refusing to run directly on head node ccdsAAI." >&2
  exit 1
fi

DONE_FILE="$OUT_DIR/$ARM_NAME/.done"
FAIL_FILE="$OUT_DIR/$ARM_NAME/.failed"
if [ -f "$DONE_FILE" ]; then
  echo "[cur5scale] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
mkdir -p "$(dirname "$FAIL_FILE")"
rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

TMP_DIR="$OUT_DIR/.tmp_cfg_scale_$$"
mkdir -p "$TMP_DIR"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config_scale.yaml" --out "$TMP_DIR"
RESOLVED="$TMP_DIR/config.resolved.yaml"

uv run python -m src.experiments.c009_agentic_mil_v2.cur5_last_token_robust_v1.run \
  --config "$RESOLVED" \
  --out "$OUT_DIR" \
  --arm "$ARM_NAME"

rm -rf "$TMP_DIR"
echo "=== [cur5scale] COMPLETE (arm=$ARM_NAME) -> $OUT_DIR ==="
