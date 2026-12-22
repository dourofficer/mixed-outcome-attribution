#!/usr/bin/env bash
set -euo pipefail

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ "$(hostname -s)" == "ccdsAAI" && "${SMOKE:-0}" != "1" ]]; then
  echo "ERROR: Refusing to run heavy curation on login/head node ccdsAAI. Run via Slurm compute node or node21." >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"

CFG="scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/config.yaml"
OUT="assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2"
SMOKE_FLAG=""
if [[ "${SMOKE:-0}" == "1" ]]; then
  OUT="${OUT}/smoke"
  SMOKE_FLAG="--smoke"
fi

mkdir -p "$OUT"
rm -f "$OUT/.failed"
trap 'touch "$OUT/.failed"' ERR

RESOLVED="$OUT/config.resolved.yaml"
uv run python -m src.utils.config resolve "$CFG" --out "$OUT"

if [[ ! -f "$OUT/.done" ]]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.data_curation_openr1_math_v2.curate \
    --config "$RESOLVED" \
    --out "$OUT" \
    $SMOKE_FLAG
  touch "$OUT/.done"
fi

echo "[data_curation_openr1_math_v2] Done -> $OUT"
