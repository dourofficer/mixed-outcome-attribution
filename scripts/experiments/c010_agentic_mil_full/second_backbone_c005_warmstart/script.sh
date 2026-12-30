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
  echo "ERROR: Refusing to run second_backbone_c005_warmstart on shared head node ccdsAAI. Offload to node13 via gpu_pool.py." >&2
  exit 1
fi

SMOKE="${SMOKE:-0}"
BACKBONE="${BACKBONE:-all}"
ARM="m3_mil_softmin_lse"
BASE_OUT="assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart"
if [[ "$SMOKE" == "1" ]]; then
  OUT_ROOT="${BASE_OUT}/smoke"
  SMOKE_FLAG=(--smoke)
else
  OUT_ROOT="${BASE_OUT}"
  SMOKE_FLAG=()
fi
mkdir -p "$OUT_ROOT"

if [[ "$BACKBONE" == "all" ]]; then
  BACKBONES=(nemotron_nano8b ministral3_8b)
elif [[ "$BACKBONE" == "nemotron_nano8b" || "$BACKBONE" == "ministral3_8b" ]]; then
  BACKBONES=("$BACKBONE")
else
  echo "ERROR: Unknown BACKBONE='$BACKBONE' (expected nemotron_nano8b, ministral3_8b, or all)" >&2
  exit 1
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-1}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi

for BB in "${BACKBONES[@]}"; do
  BB_OUT="${OUT_ROOT}/${BB}"
  mkdir -p "$BB_OUT"

  RUNTIME_CACHE="$HOME/.cache/second_bb_c005_runtime/${HOST}/${BB}"
  export TMPDIR="$RUNTIME_CACHE/tmp"
  export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
  export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
  mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

  DONE_FILE="$BB_OUT/.done"
  if [[ -f "$DONE_FILE" ]]; then
    echo "[second_backbone_c005_warmstart:${BB}] $DONE_FILE already exists, skipping."
    continue
  fi

  rm -f "$BB_OUT/.failed" "$OUT_ROOT/.failed"
  trap 'touch "$BB_OUT/.failed" "$OUT_ROOT/.failed"' ERR

  RESOLVED="$BB_OUT/config.resolved.yaml"
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$BB_OUT"

  echo "=== [second_backbone_c005_warmstart:${BB}] Stage 1: Train $ARM (SMOKE=$SMOKE) on $NUM_GPUS GPU(s) (${GPU_IDS[*]}) ==="
  if [[ ! -f "$BB_OUT/.train.done" ]]; then
    if [[ "$NUM_GPUS" -gt 1 ]]; then
      uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
        -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.train \
        --config "$RESOLVED" --out "$BB_OUT" --backbone "$BB" "${SMOKE_FLAG[@]}"
    else
      uv run python -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.train \
        --config "$RESOLVED" --out "$BB_OUT" --backbone "$BB" "${SMOKE_FLAG[@]}"
    fi
    date -Iseconds > "$BB_OUT/.train.done"
  else
    echo "[second_backbone_c005_warmstart:${BB}] Skipping finished train ($BB_OUT/.train.done)"
  fi

  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$BB_OUT/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_auroc_step']) == int(m['total_opt_steps']) else 'end best_auroc')
")

  echo "=== [second_backbone_c005_warmstart:${BB}] Stage 2: Score tags ($TAGS_TO_SCORE) ==="
  for TAG in $TAGS_TO_SCORE; do
    if [[ ! -f "$BB_OUT/scores/$ARM/$TAG/.scored" ]]; then
      echo "--- Scoring ${BB} $ARM ($TAG) across $NUM_GPUS GPU(s) ---"
      if [[ "$NUM_GPUS" -gt 1 ]]; then
        PIDS=()
        for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
          CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python \
            -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.score \
            --config "$RESOLVED" --out "$BB_OUT" --backbone "$BB" --tag "$TAG" \
            --shard-idx "$SHARD" --num-shards "$NUM_GPUS" "${SMOKE_FLAG[@]}" &
          PIDS+=($!)
        done
        FAIL=0
        for PID in "${PIDS[@]}"; do
          wait "$PID" || FAIL=1
        done
        if [[ "$FAIL" != "0" ]]; then
          echo "[second_backbone_c005_warmstart:${BB}] scoring failed for $ARM ($TAG)" >&2
          exit 1
        fi
      else
        uv run python -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.score \
          --config "$RESOLVED" --out "$BB_OUT" --backbone "$BB" --tag "$TAG" \
          --shard-idx 0 --num-shards 1 "${SMOKE_FLAG[@]}"
      fi
      mkdir -p "$BB_OUT/scores/$ARM/$TAG"
      date -Iseconds > "$BB_OUT/scores/$ARM/$TAG/.scored"
    else
      echo "[second_backbone_c005_warmstart:${BB}] Skipping finished score $TAG"
    fi
  done
  date -Iseconds > "$BB_OUT/.score.done"

  echo "=== [second_backbone_c005_warmstart:${BB}] Stage 3: Evaluate & Update 4-Backbone Comparison ==="
  uv run python -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.evaluate \
    --config "$RESOLVED" --out "$BB_OUT" --backbone "$BB" --tags end best_auroc \
    --compare-root "$OUT_ROOT" "${SMOKE_FLAG[@]}"
  date -Iseconds > "$BB_OUT/.eval.done"

  date -Iseconds > "$DONE_FILE"
  echo "=== [second_backbone_c005_warmstart:${BB}] COMPLETE -> $BB_OUT/summary.md ==="
done

if [[ -f "${OUT_ROOT}/nemotron_nano8b/.done" && -f "${OUT_ROOT}/ministral3_8b/.done" ]]; then
  date -Iseconds > "${OUT_ROOT}/.done"
  echo "=== [second_backbone_c005_warmstart] ALL BACKBONES COMPLETE -> ${OUT_ROOT}/comparison_summary.md ==="
fi
