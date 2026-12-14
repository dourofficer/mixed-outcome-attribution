#!/usr/bin/env bash
# Survival hazards supervised at every prefix, on VersaPRM and PRM800K (layer 27).
#
#   bash scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/script.sh      # rehearsal into smoke/
#
# Run it inside a Slurm allocation with one GPU (run card in the worklog). The smoke run also works on CPU.
# Rerunning is safe: a stage with its marker is skipped.
# The whole run takes minutes on one GPU, so there is no resume inside the stage.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c001_outcome_only_pilot
NAME=prefix_supervised_survival
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml

EXPECT="ps_survival_both.json"
FLAG=""
if [[ "$SMOKE" == 1 ]]; then EXPECT="ps_survival_both.json"; FLAG="--smoke"; fi

# ------------------------------------------------------------ stage: train
if [[ -f "$OUT/.train.done" ]]; then
  echo "train: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/train.log"
  # Verify artifacts, not exit codes.
  for f in $EXPECT; do
    if [[ ! -s "$OUT/$f" ]]; then echo "missing result $OUT/$f; check $OUT/logs/train.log" >&2; exit 1; fi
  done
  touch "$OUT/.train.done"
fi

touch "$OUT/.done"
echo "done -> $OUT ($EXPECT)"
