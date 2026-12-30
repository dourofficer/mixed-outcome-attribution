#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

HOST="$(hostname -s 2>/dev/null || hostname)"
if [[ "$HOST" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run granite_c005_math_warmstart on shared head node ccdsAAI. Offload to node13 via gpu_pool.py." >&2
  exit 1
fi

RUNTIME_CACHE="$HOME/.cache/granite_c005_runtime/${HOST}"
export TMPDIR="$RUNTIME_CACHE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

SMOKE="${SMOKE:-0}"
ARM="m3_mil_softmin_lse"
BASE_OUT="assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart"
if [[ "$SMOKE" == "1" ]]; then
  OUT_DIR="${BASE_OUT}/smoke"
  SMOKE_FLAG=(--smoke)
else
  OUT_DIR="${BASE_OUT}"
  SMOKE_FLAG=()
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
if [[ -f "$DONE_FILE" ]]; then
  echo "[granite_c005_math_warmstart] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

rm -f "$OUT_DIR/.failed"
trap 'touch "$OUT_DIR/.failed"' ERR

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-1}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi

echo "=== [granite_c005_math_warmstart] Stage 1: Train $ARM (SMOKE=$SMOKE) on $NUM_GPUS GPU(s) (${GPU_IDS[*]}) ==="
if [[ ! -f "$OUT_DIR/.train.done" ]]; then
  if [[ "$NUM_GPUS" -gt 1 ]]; then
    uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
      -m src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.train \
      --config "$RESOLVED" --out "$OUT_DIR" "${SMOKE_FLAG[@]}"
  else
    uv run python -m src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.train \
      --config "$RESOLVED" --out "$OUT_DIR" "${SMOKE_FLAG[@]}"
  fi
  date -Iseconds > "$OUT_DIR/.train.done"
else
  echo "[granite_c005_math_warmstart] Skipping finished train ($OUT_DIR/.train.done)"
fi

TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_auroc_step']) == int(m['total_opt_steps']) else 'end best_auroc')
")

echo "=== [granite_c005_math_warmstart] Stage 2: Score tags ($TAGS_TO_SCORE) ==="
for TAG in $TAGS_TO_SCORE; do
  if [[ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]]; then
    echo "--- Scoring $ARM ($TAG) across $NUM_GPUS GPU(s) ---"
    if [[ "$NUM_GPUS" -gt 1 ]]; then
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python \
          -m src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.score \
          --config "$RESOLVED" --out "$OUT_DIR" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" "${SMOKE_FLAG[@]}" &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [[ "$FAIL" != "0" ]]; then
        echo "[granite_c005_math_warmstart] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
    else
      uv run python -m src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.score \
        --config "$RESOLVED" --out "$OUT_DIR" --tag "$TAG" \
        --shard-idx 0 --num-shards 1 "${SMOKE_FLAG[@]}"
    fi
    mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
    date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
  else
    echo "[granite_c005_math_warmstart] Skipping finished score $TAG"
  fi
done
date -Iseconds > "$OUT_DIR/.score.done"

echo "=== [granite_c005_math_warmstart] Stage 3: Evaluate ==="
uv run python -m src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --tags end best_auroc "${SMOKE_FLAG[@]}"
date -Iseconds > "$OUT_DIR/.eval.done"

date -Iseconds > "$DONE_FILE"
echo "=== [granite_c005_math_warmstart] COMPLETE -> $OUT_DIR/summary.md ==="
