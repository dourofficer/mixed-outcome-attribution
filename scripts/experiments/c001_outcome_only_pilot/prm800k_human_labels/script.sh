#!/usr/bin/env bash
# Outcome-only methods against human first-error labels on PRM800K (layer 27).
#
#   bash scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/script.sh      # rehearsal into smoke/
#
# Run it inside a Slurm allocation with one GPU (run card in the worklog). The smoke run also works on CPU.
# Rerunning is safe: a stage with its marker is skipped.
# The whole run takes minutes on one GPU, so there is no resume inside the stage.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c001_outcome_only_pilot
NAME=prm800k_human_labels
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml

EXPECT="exp3_prm800k_L27.json"
FLAG=""
if [[ "$SMOKE" == 1 ]]; then EXPECT="exp3_prm800k_L27.json"; FLAG="--smoke"; fi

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
