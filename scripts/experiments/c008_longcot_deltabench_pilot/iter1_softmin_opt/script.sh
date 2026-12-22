#!/usr/bin/env bash
set -euo pipefail

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"

CFG="scripts/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/config.yaml"
OUT="assets/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt"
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

if [[ ! -f "$OUT/.train.done" ]]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.iter1_softmin_opt.train_and_eval \
    --config "$RESOLVED" \
    --out "$OUT" \
    $SMOKE_FLAG
  touch "$OUT/.train.done"
fi

if [[ ! -f "$OUT/.eval.done" ]]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.iter1_softmin_opt.evaluate \
    --config "$RESOLVED" \
    --out "$OUT" \
    $SMOKE_FLAG
  touch "$OUT/.eval.done"
fi

touch "$OUT/.done"
echo "[iter1_softmin_opt] Done -> $OUT"
