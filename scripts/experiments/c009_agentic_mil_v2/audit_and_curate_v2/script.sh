#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SMOKE="${SMOKE:-0}"
HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[audit_and_curate_v2] ERROR: Refusing to run Python/parquet curation directly on head node ccdsAAI." >&2
  echo "Offload via: srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 bash $0" >&2
  exit 1
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"
DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"
if [ -f "$DONE_FILE" ]; then
  echo "[audit_and_curate_v2] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

RAW_PARQUET="assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"
if [ ! -f "$RAW_PARQUET" ]; then
  mkdir -p "$(dirname "$RAW_PARQUET")"
  echo "[audit_and_curate_v2] Downloading nguyenthanhdo/trajectories-v2 parquet..."
  curl -fsSL "https://huggingface.co/datasets/nguyenthanhdo/trajectories-v2/resolve/main/data/train-00000-of-00001.parquet" -o "$RAW_PARQUET"
fi

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

uv run python -m src.experiments.c009_agentic_mil_v2.audit_and_curate_v2.curate \
  --config "$OUT_DIR/config.resolved.yaml" \
  --raw-parquet "$RAW_PARQUET" \
  --attr-dir "data/attribution" \
  --out "$OUT_DIR" \
  $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [audit_and_curate_v2] COMPLETE -> $OUT_DIR/audit_report.md ==="
