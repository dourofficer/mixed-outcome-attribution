#!/usr/bin/env bash
# C005 Gate-1 Arms 1-3: PRM800K direct discriminative step-validity LoRA on Qwen3.5-9B.
# Runs pooled_survival, within_task_hybrid, and divergence_aligned sequentially with 4-GPU sync gloo
# training, 4-GPU sharded scoring across PRM800K val/test + ProcessBench + ActPRM, and incremental eval.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1
export GLOO_SOCKET_IFNAME=lo

CAMPAIGN=c005_discriminative_step_lora
NAME=prm800k_step_lora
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
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))
echo "Detected $NGPU GPU(s): ${GPU_IDS[*]} (SMOKE=$SMOKE, MASTER_PORT=$MASTER_PORT)"

train_arm() {
  local arm="$1"
  local port_off="$2"
  if [[ -f "$OUT/.train_${arm}.done" ]]; then
    echo "train $arm: already done, skipping"
    return 0
  fi
  if [[ "$NGPU" -ge 2 ]]; then
    uv run torchrun --nproc_per_node="$NGPU" --standalone --master_port="$((MASTER_PORT + port_off))" \
      -m "src.experiments.$CAMPAIGN.$NAME.train" \
      --config "$CONFIG" --out "$OUT" --arm "$arm" $FLAG \
      2>&1 | tee "$OUT/logs/train_${arm}.log"
  else
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train" \
      --config "$CONFIG" --out "$OUT" --arm "$arm" $FLAG \
      2>&1 | tee "$OUT/logs/train_${arm}.log"
  fi
  if [[ ! -s "$OUT/checkpoints/${arm}/ckpt_best.pt" ]]; then
    echo "missing checkpoint $OUT/checkpoints/${arm}/ckpt_best.pt" >&2
    exit 1
  fi
  touch "$OUT/.train_${arm}.done"
}

score_arm() {
  local arm="$1"
  if [[ -f "$OUT/.score_${arm}.done" ]]; then
    echo "score $arm: already done, skipping"
    return 0
  fi
  local pids=()
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=${GPU_IDS[$g]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.score" \
      --config "$CONFIG" --out "$OUT" --arm "$arm" --shard-idx "$g" --num-shards "$NGPU" $FLAG \
      > "$OUT/logs/score_${arm}_s${g}.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  touch "$OUT/.score_${arm}.done"
}

DONE_ARMS=()
PORT_OFF=0
for ARM in pooled_survival within_task_hybrid divergence_aligned; do
  train_arm "$ARM" "$PORT_OFF"
  PORT_OFF=$((PORT_OFF + 1))
  score_arm "$ARM"
  DONE_ARMS+=("$ARM")
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
    --config "$CONFIG" --out "$OUT" --arms "${DONE_ARMS[@]}" $FLAG \
    2>&1 | tee "$OUT/logs/evaluate.log"
done

[[ -s "$OUT/results.json" ]]
touch "$OUT/.evaluate.done"
touch "$OUT/.done"
echo "done -> $OUT/results.json"
