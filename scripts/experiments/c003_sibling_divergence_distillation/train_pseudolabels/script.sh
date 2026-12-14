#!/usr/bin/env bash
# Gate 2a: generate train_mc direct-mode pseudo-labels (single_direct K=1 control + sibling1_direct K>1)
# across all mixed-task training failures (2,228 VersaPRM + 2,726 PRM800K).
# Shards across 4 GPUs (2 per dataset) when 4+ GPUs are visible, or 2 GPUs (1 per dataset), or 1 GPU sequentially.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=train_pseudolabels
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
  if [[ "$NGPU" -ge 4 ]]; then
    CUDA_VISIBLE_DEVICES=0 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset versaprm --shard-idx 0 --num-shards 2 $FLAG \
      > "$OUT/logs/versaprm_s0.log" 2>&1 &
    P0=$!
    CUDA_VISIBLE_DEVICES=1 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset versaprm --shard-idx 1 --num-shards 2 $FLAG \
      > "$OUT/logs/versaprm_s1.log" 2>&1 &
    P1=$!
    CUDA_VISIBLE_DEVICES=2 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k --shard-idx 0 --num-shards 2 $FLAG \
      > "$OUT/logs/prm800k_s0.log" 2>&1 &
    P2=$!
    CUDA_VISIBLE_DEVICES=3 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k --shard-idx 1 --num-shards 2 $FLAG \
      > "$OUT/logs/prm800k_s1.log" 2>&1 &
    P3=$!
    wait "$P0" "$P1" "$P2" "$P3"
  elif [[ "$NGPU" -ge 2 ]]; then
    CUDA_VISIBLE_DEVICES=0 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset versaprm --shard-idx 0 --num-shards 1 $FLAG \
      > "$OUT/logs/versaprm_s0.log" 2>&1 &
    P0=$!
    CUDA_VISIBLE_DEVICES=1 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k --shard-idx 0 --num-shards 1 $FLAG \
      > "$OUT/logs/prm800k_s0.log" 2>&1 &
    P1=$!
    wait "$P0" "$P1"
  else
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset versaprm --shard-idx 0 --num-shards 1 $FLAG 2>&1 | tee "$OUT/logs/versaprm_s0.log"
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k --shard-idx 0 --num-shards 1 $FLAG 2>&1 | tee "$OUT/logs/prm800k_s0.log"
  fi
  touch "$OUT/.run.done"
fi

if [[ -f "$OUT/.merge.done" ]]; then
  echo "merge: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
    --config "$CONFIG" --out "$OUT" --stage merge $FLAG 2>&1 | tee "$OUT/logs/merge.log"
  if [[ ! -s "$OUT/manifest.json" ]]; then echo "missing $OUT/manifest.json" >&2; exit 1; fi
  touch "$OUT/.merge.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/manifest.json"
