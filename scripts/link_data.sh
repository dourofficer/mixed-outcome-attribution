#!/usr/bin/env bash
# Link the data of the sister repo into data/. Nothing is copied; data/ is git-ignored, so run this once per clone.
#   bash scripts/link_data.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SRC=../failure-attribution-research/data
for d in lrm_traces; do
  [[ -d "$SRC/$d" ]] || { echo "missing $SRC/$d" >&2; exit 1; }
  ln -sfn "../$SRC/$d" "data/$d"
  echo "data/$d -> $(readlink "data/$d")"
done
