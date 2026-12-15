#!/bin/bash
# 1-GPU endless silent fallback worker derived from C005 (M3 Soft-Min MIL on Qwen3.5-9B bf16 LoRA).
# Designed to be launched as one independent 1-GPU duplicate per idle GPU by `gpu_session.py`:
#   - Runs indefinitely (`while true`) until preempted by SIGTERM when a real experiment starts.
#   - Uses 1 GPU (`CUDA_VISIBLE_DEVICES` set by controller) with zero multi-GPU sync overhead.
#   - Produces no console noise (controller redirects stdout/stderr to /dev/null) and writes
#     zero files inside the repository (bounded per-GPU scratch under ~/.cache/gpu-runs/fallback-work/).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE_CFG="scripts/experiments/c005_discriminative_step_lora/mil_pooling_baselines/config.yaml"
ARM="m3_mil_softmin_lse"

# Pin to 1 GPU (controller passes a single GPU ID in CUDA_VISIBLE_DEVICES / GPU_SESSION_FALLBACK_GPU).
GPU_TAG="${GPU_SESSION_FALLBACK_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU_TAG="${GPU_TAG%%,*}"
export CUDA_VISIBLE_DEVICES="$GPU_TAG"

WORK_ROOT="${FALLBACK_WORK_ROOT:-$HOME/.cache/gpu-runs/fallback-work}/gpu_${GPU_TAG}"
SCRATCH_DIR="$WORK_ROOT/current_run"
mkdir -p "$WORK_ROOT"

# Offset starting seed by GPU index so duplicate 1-GPU workers do distinct useful work.
GPU_OFFSET=0
if [[ "$GPU_TAG" =~ ^[0-9]+$ ]]; then
  GPU_OFFSET="$GPU_TAG"
fi

KAPPAS=(1.0 0.5 2.0 4.0 0.25)
CYCLE=0

while true; do
  IDX=$(( (CYCLE + GPU_OFFSET) % ${#KAPPAS[@]} ))
  KAPPA="${KAPPAS[$IDX]}"
  SEED=$((20261210 + GPU_OFFSET * 100 + CYCLE))

  # Bounded scratch dir: clear prior cycle weights so indefinite operation never fills disk.
  rm -rf "$SCRATCH_DIR"
  mkdir -p "$SCRATCH_DIR"

  uv run python -m src.utils.config resolve "$BASE_CFG" --out "$SCRATCH_DIR" >/dev/null
  RESOLVED="$SCRATCH_DIR/config.resolved.yaml"
  uv run python -c "
import pathlib, yaml
p = pathlib.Path('$RESOLVED')
cfg = yaml.safe_load(p.read_text())
cfg['params']['seed'] = int('$SEED')
cfg['params']['softmin_kappa'] = float('$KAPPA')
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
"

  MASTER_PORT="${MASTER_PORT:-$((29500 + (($$ + RANDOM) % 900)))}"
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node=1 \
    -m src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.train \
    --config "$RESOLVED" --out "$SCRATCH_DIR" --arm "$ARM"

  CYCLE=$((CYCLE + 1))
done
