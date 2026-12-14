#!/usr/bin/env bash
# On synthetic traces with a planted first error, which survival model puts its blame on the planted step? CPU only.
#
#   bash scripts/experiments/c002_single_survival_scorer/synthetic_identification/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/synthetic_identification/script.sh      # rehearsal into smoke/
#
# CPU only: params.n_jobs processes, one thread each. No GPU is used.
# Rerunning is safe: a (condition, seed) whose file exists is skipped, and so is a stage with its marker.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per joblib worker

CAMPAIGN=c002_single_survival_scorer
NAME=synthetic_identification
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
FLAG=""
[[ "$SMOKE" == 1 ]] && FLAG="--smoke"

# ------------------------------------------------------------ stage: train
if [[ -f "$OUT/.train.done" ]]; then
  echo "train: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/train.log"
  # Verify artifacts, not exit codes: one file per (condition, seed), and the summary.
  want=$(grep -o '^runs: [0-9]*' "$OUT/logs/train.log" | tail -1 | cut -d' ' -f2)
  have=$(find "$OUT/runs" -name 'seed*.json' | wc -l)
  if [[ -z "$want" || "$have" -ne "$want" || ! -s "$OUT/synthetic_identification.json" ]]; then
    echo "expected ${want:-?} seed files and a summary, found $have; check $OUT/logs/train.log" >&2; exit 1
  fi
  touch "$OUT/.train.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/synthetic_identification.json"
