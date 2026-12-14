#!/usr/bin/env bash
# Download and normalize Qwen/ProcessBench (GSM8K, MATH, OlympiadBench, Omni-MATH) into unified JSONL.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c004_lora_outcome_attribution
NAME=prep_processbench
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

if [[ -f "$OUT/.prepare.done" ]]; then
  echo "prepare: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.prepare" --config "$CONFIG" --out "$OUT" $FLAG 2>&1 | tee "$OUT/logs/prepare.log"
  if [[ ! -s "$OUT/processbench_test.jsonl" ]]; then echo "missing processbench_test.jsonl" >&2; exit 1; fi
  touch "$OUT/.prepare.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/processbench_test.jsonl"
