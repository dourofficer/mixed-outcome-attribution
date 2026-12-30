#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"

HOST="$(hostname -s 2>/dev/null || hostname)"
if [[ "$HOST" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run p1e_scaled_clean_p1_push on shared head node ccdsAAI. Offload CPU prepare/analyze/tests to node21 or GPU runs to node06." >&2
  exit 1
fi

RUNTIME_CACHE="$HOME/.cache/p1e_runtime/${HOST}"
export TMPDIR="$RUNTIME_CACHE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

SMOKE="${SMOKE:-0}"
STAGE="${STAGE:-all}"          # prepare | train | analyze | all
ARM="${ARM:-}"
SYSTEM="${SYSTEM:-both}"
NPROC="${NPROC:-1}"

CFG="scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config.yaml"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push"
if [[ "$SMOKE" == "1" ]]; then
  OUT_ROOT="${OUT_ROOT}/smoke"
fi
mkdir -p "$OUT_ROOT"
rm -f "$OUT_ROOT/.failed"
trap 'touch "$OUT_ROOT/.failed"' ERR

RESOLVED="$OUT_ROOT/config.resolved.yaml"
uv run python -m src.utils.config resolve "$CFG" --out "$OUT_ROOT"

SMOKE_FLAG=()
if [[ "$SMOKE" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi

if [[ "$STAGE" == "prepare" || "$STAGE" == "all" ]]; then
  if [[ ! -f "$OUT_ROOT/.prepare.done" ]]; then
    uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepare_p1e.py \
      --config "$RESOLVED" \
      --out-dir "$OUT_ROOT" \
      --system "$SYSTEM" \
      "${SMOKE_FLAG[@]}"
    touch "$OUT_ROOT/.prepare.done"
  else
    echo "[p1e] Skipping finished prepare ($OUT_ROOT/.prepare.done)"
  fi
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  if [[ -n "$ARM" ]]; then
    ARM_LIST=("$ARM")
  elif [[ "$SMOKE" == "1" ]]; then
    ARM_LIST=(cap_v22_dual_notail_sm05 m1_v22_dual_notail_botk3)
  else
    ARM_LIST=(
      cap_v22_dual_notail_sm05 cap_v22_hybrid_dual_notail_sm05
      m1_v22_dual_notail_botk3 m1_v22_dual_notail_botk3_sm10
    )
  fi
  for a in "${ARM_LIST[@]}"; do
    ARM_MARKER="$OUT_ROOT/.train_${a}.done"
    ARM_DIR_MARKER="$OUT_ROOT/arms/$a/.done"
    if [[ ! -f "$ARM_MARKER" && ! -f "$ARM_DIR_MARKER" ]]; then
      if [[ "$NPROC" -gt 1 ]]; then
        uv run torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
          src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/train_p1e.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      else
        uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/train_p1e.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      fi
      touch "$ARM_MARKER" "$ARM_DIR_MARKER"
    else
      echo "[p1e] Skipping finished arm $a ($ARM_DIR_MARKER)"
    fi
  done
fi

if [[ "$STAGE" == "analyze" || "$STAGE" == "all" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/analyze_p1e.py \
    --out-dir "$OUT_ROOT"
  touch "$OUT_ROOT/.analyze.done"
fi

if [[ "$STAGE" == "all" && -z "$ARM" ]]; then
  touch "$OUT_ROOT/.done"
fi
echo "[p1e] Finished STAGE=$STAGE SMOKE=$SMOKE ARM=${ARM:-ALL} NPROC=$NPROC -> $OUT_ROOT"
