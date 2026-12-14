#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=fixed_budget_distill
SMOKE=${SMOKE:-0}
STAGE=${STAGE:-all}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
FLAG=""
[[ "$SMOKE" == 1 ]] && FLAG="--smoke"

if [[ "$STAGE" == "all" || "$STAGE" == "prep" ]]; then
  if [[ ! -f "$OUT/actprm_k1_extra_fails.jsonl" ]]; then
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.prep_k1_24k" \
      --config "$CONFIG" --out "$OUT" --stage splits $FLAG
  fi
  if [[ ! -f "$OUT/actprm_k1_extra_L27.npz" ]]; then
    NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
    echo "prep_k1_24k embed: detected $NGPU GPU(s)"
    PIDS=()
    for ((g=0; g<NGPU; g++)); do
      CUDA_VISIBLE_DEVICES=$g uv run python -m "src.experiments.$CAMPAIGN.$NAME.prep_k1_24k" \
        --config "$CONFIG" --out "$OUT" --stage embed --shard-idx "$g" --num-shards "$NGPU" $FLAG \
        > "$OUT/logs/embed_s${g}.log" 2>&1 &
      PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.prep_k1_24k" \
      --config "$CONFIG" --out "$OUT" --stage merge_embed $FLAG
  fi
fi

if [[ "$STAGE" == "all" || "$STAGE" == "pseudolabels" ]]; then
  if [[ ! -f "$OUT/pseudolabels/manifest.json" ]]; then
    NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
    echo "pseudolabels: detected $NGPU GPU(s)"
    PIDS=()
    for ((g=0; g<NGPU; g++)); do
      CUDA_VISIBLE_DEVICES=$g uv run python -m "src.experiments.$CAMPAIGN.$NAME.pseudolabels" \
        --config "$CONFIG" --out "$OUT" --stage run --shard-idx "$g" --num-shards "$NGPU" $FLAG \
        > "$OUT/logs/pl_s${g}.log" 2>&1 &
      PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.pseudolabels" \
      --config "$CONFIG" --out "$OUT" --stage merge $FLAG
  fi
fi

if [[ "$STAGE" == "all" || "$STAGE" == "distill" ]]; then
  if [[ ! -f "$OUT/fixed_budget_distill.json" ]]; then
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.distill" \
      --config "$CONFIG" --out "$OUT" $FLAG
  fi
fi

if [[ "$STAGE" == "all" ]]; then
  touch "$OUT/.done"
  echo "fixed_budget_distill complete: $OUT/fixed_budget_distill.json"
fi
