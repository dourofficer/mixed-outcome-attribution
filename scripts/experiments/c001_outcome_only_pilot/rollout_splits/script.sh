#!/usr/bin/env bash
# Task-disjoint splits of VersaPRM and PRM800K with several rollouts per task.
#
#   bash scripts/experiments/c001_outcome_only_pilot/rollout_splits/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/rollout_splits/script.sh      # rehearsal into smoke/
#
# CPU only, a few minutes. The smoke run draws a handful of tasks per split; it still reads the whole source file.
# Rerunning is safe: a stage with its marker is skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c001_outcome_only_pilot
NAME=rollout_splits
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
G() { uv run python -m src.utils.run_config get "$CONFIG" "$1"; }

# ---------------------------------------------------------- stage: versaprm
if [[ -f "$OUT/.versaprm.done" ]]; then
  echo "versaprm: already done, skipping"
else
  SIZES=(--n-train-mc "$(G setup.dataset.0.content.splits.train_mc.tasks)" --n-train-k1-extra "$(G setup.dataset.0.content.splits.train_k1_extra.tasks)"
         --n-val "$(G setup.dataset.0.content.splits.val.tasks)" --n-test "$(G setup.dataset.0.content.splits.test.tasks)")
  if [[ "$SMOKE" == 1 ]]; then
    SIZES=(--n-train-mc "$(G params.smoke_tasks.train)" --n-train-k1-extra "$(G params.smoke_tasks.extra)" --n-val "$(G params.smoke_tasks.val)" --n-test "$(G params.smoke_tasks.test)")
  fi
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.versaprm" \
    --src "$(G setup.dataset.0.content.source)" --out "$OUT" --seed "$(G setup.dataset.0.content.seed)" \
    --k-mc "$(G setup.dataset.0.content.splits.train_mc.k)" \
    --min-steps "$(G setup.dataset.0.content.filter.min_steps)" --max-steps "$(G setup.dataset.0.content.filter.max_steps)" \
    --max-chars "$(G setup.dataset.0.content.filter.max_chars)" "${SIZES[@]}" > "$OUT/logs/versaprm.log" 2>&1
  [[ -s "$OUT/versaprm_splits.jsonl" && -s "$OUT/versaprm_summary.json" ]] || { echo "versaprm split missing; check $OUT/logs/versaprm.log" >&2; exit 1; }
  echo "versaprm: $(wc -l < "$OUT/versaprm_splits.jsonl") traces"
  touch "$OUT/.versaprm.done"
fi

# ----------------------------------------------------------- stage: prm800k
if [[ -f "$OUT/.prm800k.done" ]]; then
  echo "prm800k: already done, skipping"
else
  SIZES=(--n-train-tasks "$(G setup.dataset.1.content.splits.train_mc.tasks)" --n-val-tasks "$(G setup.dataset.1.content.splits.val.tasks)")
  if [[ "$SMOKE" == 1 ]]; then SIZES=(--n-train-tasks "$(G params.smoke_tasks.train)" --n-val-tasks "$(G params.smoke_tasks.val)"); fi
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.prm800k" \
    --src "$(G setup.dataset.1.content.source)" --out "$OUT" --seed "$(G setup.dataset.1.content.seed)" \
    --max-k "$(G setup.dataset.1.content.splits.train_mc.max_k)" \
    --min-steps "$(G setup.dataset.1.content.filter.min_steps)" --max-steps "$(G setup.dataset.1.content.filter.max_steps)" \
    --max-chars "$(G setup.dataset.1.content.filter.max_chars)" "${SIZES[@]}" > "$OUT/logs/prm800k.log" 2>&1
  [[ -s "$OUT/prm800k_splits.jsonl" && -s "$OUT/prm800k_summary.json" ]] || { echo "prm800k split missing; check $OUT/logs/prm800k.log" >&2; exit 1; }
  echo "prm800k: $(wc -l < "$OUT/prm800k_splits.jsonl") traces"
  touch "$OUT/.prm800k.done"
fi

touch "$OUT/.done"
echo "done -> $OUT"
