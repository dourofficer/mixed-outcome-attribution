#!/usr/bin/env bash
# The factorised survival and progress model and the two C001 scorers retrained beside it, scored on validation.
#
#   bash scripts/experiments/c002_single_survival_scorer/factorised_survival/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/factorised_survival/script.sh      # rehearsal into smoke/
#
# Run it inside a Slurm allocation with one GPU (run card in the worklog). The smoke run also works on CPU.
# Rerunning is safe: a trained model whose seed file exists is skipped, and so is a stage with its marker.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c002_single_survival_scorer
NAME=factorised_survival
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
  # Verify artifacts, not exit codes: one seed file per trained model, and the summary.
  want=$(grep -o '^runs: [0-9]*' "$OUT/logs/train.log" | tail -1 | cut -d' ' -f2)
  have=$(find "$OUT/runs" -name 'seed*.json' | wc -l)
  if [[ -z "$want" || "$have" -ne "$want" || ! -s "$OUT/factorised_survival_val.json" ]]; then
    echo "expected ${want:-?} seed files and a summary, found $have; check $OUT/logs/train.log" >&2; exit 1
  fi
  touch "$OUT/.train.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/factorised_survival_val.json"
