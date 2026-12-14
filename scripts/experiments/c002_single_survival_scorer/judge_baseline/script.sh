#!/usr/bin/env bash
# Zero-shot Qwen3-8B judge of the first error step on the failed test traces of VersaPRM and PRM800K.
#
#   bash scripts/experiments/c002_single_survival_scorer/judge_baseline/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/judge_baseline/script.sh      # rehearsal into smoke/
#
# Run it inside a Slurm allocation with one GPU (run card in the worklog); the smoke run needs the GPU too.
# Rerunning is safe: a trace with a row in its .jsonl is skipped, and so is a stage with its marker.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c002_single_survival_scorer
NAME=judge_baseline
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

# ------------------------------------------------------------ stage: judge (GPU)
if [[ -f "$OUT/.judge.done" ]]; then
  echo "judge: already done, skipping"
else
  # The stage itself checks that every evaluated trace has a row before it returns.
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" --stage judge $FLAG 2>&1 | tee "$OUT/logs/judge.log"
  touch "$OUT/.judge.done"
fi

# ------------------------------------------------------------ stage: score (CPU)
if [[ -f "$OUT/.score.done" ]]; then
  echo "score: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" --stage score $FLAG 2>&1 | tee "$OUT/logs/score.log"
  if [[ ! -s "$OUT/judge_baseline.json" ]]; then echo "missing $OUT/judge_baseline.json; check $OUT/logs/score.log" >&2; exit 1; fi
  touch "$OUT/.score.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/judge_baseline.json"
