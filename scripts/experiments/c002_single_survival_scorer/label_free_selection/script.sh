#!/usr/bin/env bash
# Label-free selection rules over the settings of ps_fixes and factorised_survival, against validation step labels.
#
#   bash scripts/experiments/c002_single_survival_scorer/label_free_selection/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/label_free_selection/script.sh      # rehearsal into smoke/
#
# CPU only, seconds: it reads two summary files and trains nothing.
# Rerunning is safe: the one stage is skipped when its marker exists.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c002_single_survival_scorer
NAME=label_free_selection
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

# ------------------------------------------------------------ stage: select
if [[ -f "$OUT/.select.done" ]]; then
  echo "select: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/select.log"
  # Verify artifacts, not exit codes: the result file holds as many candidates as the log line reports.
  want=$(grep -o '^candidates: [0-9]*' "$OUT/logs/select.log" | tail -1 | cut -d' ' -f2)
  have=$(uv run python -c "import json,sys; print(len(json.load(open(sys.argv[1]))['candidates']))" "$OUT/label_free_selection.json")
  if [[ -z "$want" || "$want" -eq 0 || "$have" -ne "$want" ]]; then
    echo "expected ${want:-?} candidates in the result file, found $have; check $OUT/logs/select.log" >&2; exit 1
  fi
  touch "$OUT/.select.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/label_free_selection.json"
