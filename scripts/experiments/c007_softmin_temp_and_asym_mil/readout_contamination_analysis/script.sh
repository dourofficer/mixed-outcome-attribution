#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "$(hostname -s)" = "ccdsAAI" ]; then
  echo "Refusing to run CPU analysis on head node ccdsAAI; offload via srun or node21." >&2
  exit 1
fi

SMOKE="${SMOKE:-0}"
FORCE="${FORCE:-0}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"
on_err() {
  date -Iseconds > "$FAIL_FILE"
}
trap on_err ERR

if [ -f "$DONE_FILE" ] && [ "$FORCE" != "1" ]; then
  echo "[readout_contamination_analysis] $DONE_FILE already exists (set FORCE=1 to refresh)."
  exit 0
fi
rm -f "$FAIL_FILE"

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
RESOLVED="$OUT_DIR/config.resolved.yaml"

uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.readout_contamination_analysis.analyze \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [readout_contamination_analysis] DONE ($DONE_FILE) ==="
