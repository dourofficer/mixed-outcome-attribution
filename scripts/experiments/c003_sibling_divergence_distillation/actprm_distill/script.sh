#!/usr/bin/env bash
# ActPRM locked 10-seed distillation + D003 outcome-only baselines on frozen Layer-27 embeddings.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=actprm_distill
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

if [[ -f "$OUT/.eval.done" ]]; then
  echo "eval: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/eval.log"
  if [[ ! -s "$OUT/actprm_distill.json" ]]; then echo "missing actprm_distill.json" >&2; exit 1; fi
  touch "$OUT/.eval.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/actprm_distill.json"
