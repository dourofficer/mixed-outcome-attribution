#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

SMOKE="${SMOKE:-0}"
PARQUET_DIR="${PARQUET_DIR:-data/openr1_math_220k_all}"

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"
on_err() { date -Iseconds > "$FAIL_FILE"; }
trap on_err ERR

if [ -f "$DONE_FILE" ]; then
  echo "[data_curation_openr1_math] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
uv run python -m src.experiments.c008_longcot_deltabench_pilot.data_curation_openr1_math.curate \
  --config "$OUT_DIR/config.resolved.yaml" \
  --out "$OUT_DIR" \
  --parquet-dir "$PARQUET_DIR" \
  $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [data_curation_openr1_math] DONE ($DONE_FILE) ==="
