#!/usr/bin/env bash
# Gate 2b: single-trace student distillation on frozen Layer-27 embeddings (val sweep + locked 10-seed test).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=distill_student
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

if [[ -f "$OUT/.val.done" ]]; then
  echo "val: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" --stage val $FLAG 2>&1 | tee "$OUT/logs/val.log"
  if [[ ! -s "$OUT/distill_val.json" ]]; then echo "missing $OUT/distill_val.json" >&2; exit 1; fi
  touch "$OUT/.val.done"
fi

if [[ -f "$OUT/.test.done" ]]; then
  echo "test: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" --config "$CONFIG" --out "$OUT" --stage test $FLAG 2>&1 | tee "$OUT/logs/test.log"
  if [[ ! -s "$OUT/distill_test.json" ]]; then echo "missing $OUT/distill_test.json" >&2; exit 1; fi
  touch "$OUT/.test.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/distill_test.json"
