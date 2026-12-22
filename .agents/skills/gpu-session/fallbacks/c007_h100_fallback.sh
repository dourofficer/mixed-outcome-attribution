#!/bin/bash
# Hopper-safe 1-GPU endless silent fallback worker (C007 Soft-Min MIL on Qwen3.5-9B bf16 LoRA).
# Uses mil_train_eval.patch_triton_hopper_workaround() so H100 (sm_90) runs cleanly with Triton 3.2.0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

BASE_CFG="scripts/experiments/c007_softmin_temp_and_asym_mil/softmin_kappa_sweep/config.yaml"
ARMS=("softmin_k050_mixed" "softmin_k200_mixed" "softmin_k025_mixed" "softmin_k400_mixed")

GPU_TAG="${GPU_SESSION_FALLBACK_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU_TAG="${GPU_TAG%%,*}"
export CUDA_VISIBLE_DEVICES="$GPU_TAG"

WORK_ROOT="${FALLBACK_WORK_ROOT:-$HOME/.cache/gpu-runs/fallback-work}/gpu_${GPU_TAG}"
SCRATCH_DIR="$WORK_ROOT/current_run"
mkdir -p "$WORK_ROOT"

GPU_OFFSET=0
if [[ "$GPU_TAG" =~ ^[0-9]+$ ]]; then
  GPU_OFFSET="$GPU_TAG"
fi

CYCLE=0
while true; do
  IDX=$(( (CYCLE + GPU_OFFSET) % ${#ARMS[@]} ))
  ARM="${ARMS[$IDX]}"
  SEED=$((20261215 + GPU_OFFSET * 100 + CYCLE))

  rm -rf "$SCRATCH_DIR"
  mkdir -p "$SCRATCH_DIR"

  uv run python -m src.utils.config resolve "$BASE_CFG" --out "$SCRATCH_DIR" >/dev/null
  RESOLVED="$SCRATCH_DIR/config.resolved.yaml"
  uv run python -c "
import pathlib, yaml
p = pathlib.Path('$RESOLVED')
cfg = yaml.safe_load(p.read_text())
cfg['params']['seed'] = int('$SEED')
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
"

  uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.softmin_kappa_sweep.run \
    --config "$RESOLVED" --out "$SCRATCH_DIR" --arm "$ARM"

  CYCLE=$((CYCLE + 1))
done
