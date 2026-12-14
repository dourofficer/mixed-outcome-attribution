#!/usr/bin/env bash
# Frozen Qwen3-8B prompt and step embeddings of every trace in the two split files.
#
#   bash scripts/experiments/c001_outcome_only_pilot/step_embeddings/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/step_embeddings/script.sh      # rehearsal into smoke/
#
# Run it inside a Slurm allocation with one GPU (run card in the worklog); it uses the first visible card.
# Rerunning is safe: a stage with its marker is skipped.
# One process, one merged file per layer written at the end: a killed stage starts again from its first trace.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1   # every sync reinstalls the flash-attn wheel, which races between parallel runs; run `uv sync` once by hand

CAMPAIGN=c001_outcome_only_pilot
NAME=step_embeddings
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
G() { uv run python -m src.utils.run_config get "$CONFIG" "$1"; }
MODEL=$(G setup.model.content.path)
MAXLEN=$(G setup.model.content.max_seq_len)
SPLITS=assets/experiments/$CAMPAIGN/rollout_splits

if [[ "$SMOKE" == 1 ]]; then
  # Same code path on a handful of VersaPRM traces, with the batched-against-single parity check.
  if [[ -f "$OUT/.versaprm.done" ]]; then
    echo "smoke: already done, skipping"
  else
    # shellcheck disable=SC2046
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.extract" --splits "$SPLITS/versaprm_splits.jsonl" --model "$MODEL" --out "$OUT" \
      --max-seq-len "$MAXLEN" --layer-fracs $(G params.versaprm.layer_fracs) --max-batch "$(G params.versaprm.max_batch)" \
      --smoke "$(G params.smoke_traces)" 2>&1 | tee "$OUT/logs/smoke.log"
    [[ -s "$OUT/smoke_L27.npz" ]] || { echo "smoke embedding missing" >&2; exit 1; }
    touch "$OUT/.versaprm.done"
  fi
else
  for DS in versaprm prm800k; do
    if [[ -f "$OUT/.$DS.done" ]]; then
      echo "$DS: already done, skipping"
      continue
    fi
    PREFIX=$(G params.$DS.prefix)
    # shellcheck disable=SC2046
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.extract" --splits "$SPLITS/${DS}_splits.jsonl" --model "$MODEL" --out "$OUT" \
      --max-seq-len "$MAXLEN" --layer-fracs $(G params.$DS.layer_fracs) --max-batch "$(G params.$DS.max_batch)" \
      --prefix "$PREFIX" 2>&1 | tee "$OUT/logs/$DS.log"
    # Verify artifacts, not exit codes: the file of the deepest layer, and one row per trace kept.
    uv run python - "$OUT/${PREFIX}L27.npz" <<'PY'
import sys, numpy as np
z = np.load(sys.argv[1])
n, steps = len(z["lengths"]), int(z["lengths"].sum())
assert z["prompt_emb"].shape[0] == n and z["step_emb"].shape[0] == steps, "row counts do not match"
print(f"{sys.argv[1]}: {n} traces, {steps} steps, d={z['step_emb'].shape[1]}")
PY
    touch "$OUT/.$DS.done"
  done
fi

touch "$OUT/.done"
echo "done -> $OUT"
