#!/usr/bin/env bash
# ActPRM data preparation: strictly task-disjoint K=2 splits + 4-GPU frozen Qwen3-8B Layer-27 embedding extraction.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=actprm_prep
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

# ------------------------------------------------------------ stage: splits (CPU)
if [[ -f "$OUT/.splits.done" ]]; then
  echo "splits: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.splits" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/splits.log"
  if [[ ! -s "$OUT/actprm_splits.jsonl" ]]; then echo "missing actprm_splits.jsonl" >&2; exit 1; fi
  touch "$OUT/.splits.done"
fi

# ------------------------------------------------------------ stage: embed (GPU, sharded)
if [[ -f "$OUT/.embed.done" ]]; then
  echo "embed: already done, skipping"
else
  NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
  echo "Detected $NGPU GPU(s)"
  PIDS=()
  for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g uv run python -m "src.experiments.$CAMPAIGN.$NAME.embed" \
      --config "$CONFIG" --out "$OUT" --stage shard --shard-idx "$g" --num-shards "$NGPU" $FLAG \
      > "$OUT/logs/embed_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.embed" --config "$CONFIG" --out "$OUT" --stage merge $FLAG 2>&1 | tee "$OUT/logs/merge.log"
  if [[ ! -s "$OUT/actprm_L27.npz" ]]; then echo "missing actprm_L27.npz" >&2; exit 1; fi
  touch "$OUT/.embed.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/actprm_L27.npz"
