#!/usr/bin/env bash
# C004 ActPRM feasibility pilot: generative two-LoRA Bayes-factor scorer (mixed_within_task vs pooled_matched vs pooled_full).
# Runs arm-by-arm (train A & B in parallel on 2 GPUs -> sharded dual-adapter scoring -> incremental evaluation).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c004_lora_outcome_attribution
NAME=gen_ab_sft_pilot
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

if [[ "$SMOKE" == 1 ]]; then
  ARMS=("mixed_within_task" "pooled_matched")
else
  ARMS=("mixed_within_task" "pooled_matched" "pooled_full")
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NGPU=${#GPU_IDS[@]}
else
  NGPU=$(uv run python -c "import torch; print(max(1, torch.cuda.device_count()))")
  GPU_IDS=()
  for ((g=0; g<NGPU; g++)); do GPU_IDS+=("$g"); done
fi
echo "Detected $NGPU GPU(s): ${GPU_IDS[*]} (SMOKE=$SMOKE, ARMS=${ARMS[*]})"

DONE_ARMS=()
for ARM in "${ARMS[@]}"; do
  # ------------------------------------------------------------ train A & B
  if [[ -f "$OUT/.train_${ARM}.done" ]]; then
    echo "train $ARM: already done, skipping"
  else
    if [[ "$NGPU" -ge 2 ]]; then
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train" \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --side A $FLAG \
        > "$OUT/logs/train_${ARM}_A.log" 2>&1 &
      PID_A=$!
      CUDA_VISIBLE_DEVICES=${GPU_IDS[1]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train" \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --side B $FLAG \
        > "$OUT/logs/train_${ARM}_B.log" 2>&1 &
      PID_B=$!
      wait "$PID_A"
      wait "$PID_B"
    else
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train" \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --side A $FLAG \
        2>&1 | tee "$OUT/logs/train_${ARM}_A.log"
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train" \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --side B $FLAG \
        2>&1 | tee "$OUT/logs/train_${ARM}_B.log"
    fi
    if [[ ! -s "$OUT/adapters/$ARM/adapter_A_best.pt" || ! -s "$OUT/adapters/$ARM/adapter_B_best.pt" ]]; then
      echo "missing adapter checkpoints for $ARM" >&2
      exit 1
    fi
    touch "$OUT/.train_${ARM}.done"
  fi

  # ------------------------------------------------------------ score ID + OOD (sharded across NGPU)
  if [[ -f "$OUT/.score_${ARM}.done" ]]; then
    echo "score $ARM: already done, skipping"
  else
    PIDS=()
    for ((g=0; g<NGPU; g++)); do
      CUDA_VISIBLE_DEVICES=${GPU_IDS[$g]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.score" \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --shard-idx "$g" --num-shards "$NGPU" $FLAG \
        > "$OUT/logs/score_${ARM}_s${g}.log" 2>&1 &
      PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
      wait "$pid"
    done
    touch "$OUT/.score_${ARM}.done"
  fi

  DONE_ARMS+=("$ARM")
  # ------------------------------------------------------------ incremental evaluate
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
    --config "$CONFIG" --out "$OUT" --arms "${DONE_ARMS[@]}" \
    2>&1 | tee "$OUT/logs/evaluate.log"
done

if [[ ! -s "$OUT/results.json" ]]; then
  echo "missing results.json" >&2
  exit 1
fi
touch "$OUT/.evaluate.done"
touch "$OUT/.done"
echo "done -> $OUT/results.json"
