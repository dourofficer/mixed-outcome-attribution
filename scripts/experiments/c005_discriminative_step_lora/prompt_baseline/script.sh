#!/usr/bin/env bash
# C005 Arm 0: Frozen Qwen3.5-9B zero-shot direct prompting judge across PRM800K, ProcessBench, and ActPRM.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c005_discriminative_step_lora
NAME=prompt_baseline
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

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NGPU=${#GPU_IDS[@]}
else
  NGPU=$(uv run python -c "import torch; print(max(1, torch.cuda.device_count()))")
  GPU_IDS=()
  for ((g=0; g<NGPU; g++)); do GPU_IDS+=("$g"); done
fi
echo "Detected $NGPU GPU(s): ${GPU_IDS[*]} (SMOKE=$SMOKE)"

if [[ -f "$OUT/.score.done" ]]; then
  echo "score: already done, skipping"
else
  PIDS=()
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=${GPU_IDS[$g]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.score" \
      --config "$CONFIG" --out "$OUT" --shard-idx "$g" --num-shards "$NGPU" $FLAG \
      > "$OUT/logs/score_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  touch "$OUT/.score.done"
fi

uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
  --config "$CONFIG" --out "$OUT" $FLAG \
  2>&1 | tee "$OUT/logs/evaluate.log"

[[ -s "$OUT/results.json" ]]
touch "$OUT/.evaluate.done"
touch "$OUT/.done"
echo "done -> $OUT/results.json"
