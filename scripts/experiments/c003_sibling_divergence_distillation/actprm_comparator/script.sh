#!/usr/bin/env bash
# ActPRM Gate 1a/1b comparator audit, Gate 2a train pseudo-labels, and test direct judge reference (4-GPU sharded).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=actprm_comparator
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

if [[ -f "$OUT/.run.done" ]]; then
  echo "run: already done, skipping"
else
  NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
  echo "Detected $NGPU GPU(s)"
  PIDS=()
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --shard-idx "$g" --num-shards "$NGPU" $FLAG \
      > "$OUT/logs/run_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  touch "$OUT/.run.done"
fi

if [[ -f "$OUT/.score.done" ]]; then
  echo "merge_score: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" --stage merge_score $FLAG 2>&1 | tee "$OUT/logs/merge_score.log"
  if [[ ! -s "$OUT/actprm_comparator.json" ]]; then echo "missing actprm_comparator.json" >&2; exit 1; fi
  touch "$OUT/.score.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/actprm_comparator.json"
