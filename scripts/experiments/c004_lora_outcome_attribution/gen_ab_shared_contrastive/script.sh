#!/usr/bin/env bash
# C004 follow-up: Stage-1 10k non-mixed pi_style warmup + 4 Stage-2 within-task arms on ActPRM I_mix.
# Optimized for 4x A100 (also supports 2x or 1x GPU cleanly):
#   Stage 1:  4-GPU sync torchrun (pi_style on 10,000 non-mixed traces)
#   Cache:    4-GPU sharded pi_style scoring (I_mix pairs + 4 eval benchmarks)
#   Stage 2A: GPU 0 = shared_gen_ab A, GPU 1 = shared_gen_ab B, GPUs 2-3 = shared_dpo_min (2-GPU sync)
#   Stage 2B: GPUs 0-1 = shared_gedi_sum (2-GPU sync), GPUs 2-3 = shared_gedi_min (2-GPU sync)
#   Scoring:  4-GPU sharded scoring + incremental evaluation for all arms
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1
export GLOO_SOCKET_IFNAME=lo

CAMPAIGN=c004_lora_outcome_attribution
NAME=gen_ab_shared_contrastive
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

# ============================================================ Stage 1: pi_style (10k non-mixed traces)
if [[ -f "$OUT/.stage1.done" ]]; then
  echo "stage1 pi_style: already done, skipping"
else
  if [[ "$NGPU" -ge 2 ]]; then
    uv run torchrun --nproc_per_node="$NGPU" --standalone --master_port="$MASTER_PORT" \
      -m "src.experiments.$CAMPAIGN.$NAME.train_stage1" \
      --config "$CONFIG" --out "$OUT" $FLAG \
      2>&1 | tee "$OUT/logs/train_stage1.log"
  else
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage1" \
      --config "$CONFIG" --out "$OUT" $FLAG \
      2>&1 | tee "$OUT/logs/train_stage1.log"
  fi
  if [[ ! -s "$OUT/adapters/pi_style/adapter_style_best.pt" ]]; then
    echo "missing Stage-1 checkpoint adapter_style_best.pt" >&2
    exit 1
  fi
  touch "$OUT/.stage1.done"
fi

# ============================================================ Pre-cache pi_style on pairs + eval splits
if [[ -f "$OUT/.cache_style.done" ]]; then
  echo "cache_style: already done, skipping"
else
  PIDS=()
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=${GPU_IDS[$g]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.cache_style" \
      --config "$CONFIG" --out "$OUT" --shard-idx "$g" --num-shards "$NGPU" $FLAG \
      > "$OUT/logs/cache_style_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  touch "$OUT/.cache_style.done"
fi

DONE_ARMS=("pi_style")
uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
  --config "$CONFIG" --out "$OUT" --arms "${DONE_ARMS[@]}" \
  2>&1 | tee "$OUT/logs/evaluate.log"

# ============================================================ Stage 2A: shared_gen_ab + shared_dpo_min
if [[ "$NGPU" -ge 4 ]]; then
  PIDS=()
  if [[ ! -f "$OUT/.train_shared_gen_ab.done" ]]; then
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
      --config "$CONFIG" --out "$OUT" --side A $FLAG \
      > "$OUT/logs/train_shared_gen_ab_A.log" 2>&1 &
    PIDS+=($!)
    CUDA_VISIBLE_DEVICES=${GPU_IDS[1]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
      --config "$CONFIG" --out "$OUT" --side B $FLAG \
      > "$OUT/logs/train_shared_gen_ab_B.log" 2>&1 &
    PIDS+=($!)
  fi
  if [[ ! -f "$OUT/.train_shared_dpo_min.done" ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_IDS[2]},${GPU_IDS[3]}" uv run torchrun \
      --nproc_per_node=2 --standalone --master_port="$((MASTER_PORT + 1))" \
      -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_dpo_min $FLAG \
      > "$OUT/logs/train_shared_dpo_min.log" 2>&1 &
    PIDS+=($!)
  fi
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  if [[ ! -f "$OUT/.train_shared_gen_ab.done" ]]; then
    [[ -s "$OUT/adapters/shared_gen_ab/adapter_A_best.pt" && -s "$OUT/adapters/shared_gen_ab/adapter_B_best.pt" ]]
    touch "$OUT/.train_shared_gen_ab.done"
  fi
  if [[ ! -f "$OUT/.train_shared_dpo_min.done" ]]; then
    [[ -s "$OUT/adapters/shared_dpo_min/adapter_A_best.pt" ]]
    touch "$OUT/.train_shared_dpo_min.done"
  fi
else
  if [[ ! -f "$OUT/.train_shared_gen_ab.done" ]]; then
    if [[ "$NGPU" -ge 2 ]]; then
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
        --config "$CONFIG" --out "$OUT" --side A $FLAG > "$OUT/logs/train_shared_gen_ab_A.log" 2>&1 &
      PID_A=$!
      CUDA_VISIBLE_DEVICES=${GPU_IDS[1]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
        --config "$CONFIG" --out "$OUT" --side B $FLAG > "$OUT/logs/train_shared_gen_ab_B.log" 2>&1 &
      PID_B=$!
      wait "$PID_A"
      wait "$PID_B"
    else
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
        --config "$CONFIG" --out "$OUT" --side A $FLAG 2>&1 | tee "$OUT/logs/train_shared_gen_ab_A.log"
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_sft" \
        --config "$CONFIG" --out "$OUT" --side B $FLAG 2>&1 | tee "$OUT/logs/train_shared_gen_ab_B.log"
    fi
    [[ -s "$OUT/adapters/shared_gen_ab/adapter_A_best.pt" && -s "$OUT/adapters/shared_gen_ab/adapter_B_best.pt" ]]
    touch "$OUT/.train_shared_gen_ab.done"
  fi
  if [[ ! -f "$OUT/.train_shared_dpo_min.done" ]]; then
    if [[ "$NGPU" -ge 2 ]]; then
      uv run torchrun --nproc_per_node="$NGPU" --standalone --master_port="$((MASTER_PORT + 1))" \
        -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
        --config "$CONFIG" --out "$OUT" --arm shared_dpo_min $FLAG 2>&1 | tee "$OUT/logs/train_shared_dpo_min.log"
    else
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
        --config "$CONFIG" --out "$OUT" --arm shared_dpo_min $FLAG 2>&1 | tee "$OUT/logs/train_shared_dpo_min.log"
    fi
    [[ -s "$OUT/adapters/shared_dpo_min/adapter_A_best.pt" ]]
    touch "$OUT/.train_shared_dpo_min.done"
  fi
fi

score_arm "shared_gen_ab"
DONE_ARMS+=("shared_gen_ab")
score_arm "shared_dpo_min"
DONE_ARMS+=("shared_dpo_min")
uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
  --config "$CONFIG" --out "$OUT" --arms "${DONE_ARMS[@]}" \
  2>&1 | tee "$OUT/logs/evaluate.log"

# ============================================================ Stage 2B: shared_gedi_sum & shared_gedi_min
if [[ -f "$OUT/.train_shared_gedi_pair.done" ]]; then
  echo "train shared_gedi_sum & shared_gedi_min: already done, skipping"
else
  if [[ "$NGPU" -ge 4 ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_IDS[0]},${GPU_IDS[1]}" uv run torchrun \
      --nproc_per_node=2 --standalone --master_port="$((MASTER_PORT + 2))" \
      -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_sum $FLAG \
      > "$OUT/logs/train_shared_gedi_sum.log" 2>&1 &
    PID_SUM=$!
    CUDA_VISIBLE_DEVICES="${GPU_IDS[2]},${GPU_IDS[3]}" uv run torchrun \
      --nproc_per_node=2 --standalone --master_port="$((MASTER_PORT + 3))" \
      -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_min $FLAG \
      > "$OUT/logs/train_shared_gedi_min.log" 2>&1 &
    PID_MIN=$!
    wait "$PID_SUM"
    wait "$PID_MIN"
  elif [[ "$NGPU" -ge 2 ]]; then
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_sum $FLAG \
      > "$OUT/logs/train_shared_gedi_sum.log" 2>&1 &
    PID_SUM=$!
    CUDA_VISIBLE_DEVICES=${GPU_IDS[1]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_min $FLAG \
      > "$OUT/logs/train_shared_gedi_min.log" 2>&1 &
    PID_MIN=$!
    wait "$PID_SUM"
    wait "$PID_MIN"
  else
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_sum $FLAG 2>&1 | tee "$OUT/logs/train_shared_gedi_sum.log"
    CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} uv run python -m "src.experiments.$CAMPAIGN.$NAME.train_stage2_contrastive" \
      --config "$CONFIG" --out "$OUT" --arm shared_gedi_min $FLAG 2>&1 | tee "$OUT/logs/train_shared_gedi_min.log"
  fi
  [[ -s "$OUT/adapters/shared_gedi_sum/adapter_A_best.pt" && -s "$OUT/adapters/shared_gedi_sum/adapter_B_best.pt" ]]
  [[ -s "$OUT/adapters/shared_gedi_min/adapter_A_best.pt" && -s "$OUT/adapters/shared_gedi_min/adapter_B_best.pt" ]]
  touch "$OUT/.train_shared_gedi_pair.done"
fi

score_arm "shared_gedi_sum"
DONE_ARMS+=("shared_gedi_sum")
score_arm "shared_gedi_min"
DONE_ARMS+=("shared_gedi_min")
uv run python -m "src.experiments.$CAMPAIGN.$NAME.evaluate" \
  --config "$CONFIG" --out "$OUT" --arms "${DONE_ARMS[@]}" \
  2>&1 | tee "$OUT/logs/evaluate.log"

if [[ ! -s "$OUT/results.json" ]]; then
  echo "missing results.json" >&2
  exit 1
fi
touch "$OUT/.evaluate.done"
touch "$OUT/.done"
echo "done -> $OUT/results.json"
