#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
OUT_ROOT="${1:-$REPO/assets/experiments/c010_agentic_mil_full/p234_method_design}"

echo "=== C010 p234_method_design status ($OUT_ROOT) ==="
for arm in \
  m1_v24_causal_sm10 \
  m1_v24_lookw2_sm10 \
  m1_v24_causal_sm10_pref25 \
  m1_v24_lookw2_sm10_pref25 \
  cap_v24_causal_sm10 \
  cap_v24_lookw2_sm10 \
  cap_v24_causal_sm10_pref25 \
  cap_v24_lookw2_sm10_pref25
do
  adir="$OUT_ROOT/arms/$arm"
  if [[ -f "$adir/.done" ]]; then
    state="DONE"
  elif [[ -f "$adir/eval_history.json" ]]; then
    state="RUNNING"
  else
    state="PENDING"
  fi
  n_ev=0
  if [[ -f "$adir/eval_history.json" ]]; then
    n_ev=$(grep -c '"tag":' "$adir/eval_history.json" || true)
  fi
  printf "  %-28s  %-7s  evals=%s/7\n" "$arm" "$state" "$n_ev"
done
