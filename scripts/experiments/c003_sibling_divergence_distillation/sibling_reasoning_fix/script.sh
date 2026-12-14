#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=sibling_reasoning_fix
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

if [[ -f "$OUT/sibling_reasoning_fix.json" ]]; then
  echo "sibling_reasoning_fix: already done, skipping"
else
  if [[ "$SMOKE" == 1 ]]; then
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run $FLAG
  else
    NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
    echo "Detected $NGPU GPU(s)"
    if [[ "$NGPU" -ge 2 ]]; then
      CUDA_VISIBLE_DEVICES=0 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
        --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k \
        > "$OUT/logs/run_prm800k.log" 2>&1 &
      PID0=$!
      CUDA_VISIBLE_DEVICES=1 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
        --config "$CONFIG" --out "$OUT" --stage run --dataset actprm \
        > "$OUT/logs/run_actprm.log" 2>&1 &
      PID1=$!
      wait "$PID0"
      wait "$PID1"
    else
      uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
        --config "$CONFIG" --out "$OUT" --stage run
    fi
  fi
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
    --config "$CONFIG" --out "$OUT" --stage score $FLAG
fi

touch "$OUT/.done"
echo "sibling_reasoning_fix complete: $OUT/sibling_reasoning_fix.json"
