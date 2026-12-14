#!/bin/bash
# Build report.pdf: regenerate tables and figures from the result files of campaign C001
# (assets/experiments/c001_outcome_only_pilot/), then compile report.tex twice with pdflatex. Aux files go to build/.
# ASSETS=0 skips the regeneration.
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "${ASSETS:-1}" = 1 ]; then
  (cd "$HERE/../../.." && uv run python "$HERE/make_assets.py")
fi
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error report.tex >/dev/null || { grep -A3 "^!" build/report.log | head -30; exit 1; }
$TEX report.tex >/dev/null
cp build/report.pdf report.pdf
echo "== report: $(grep -E 'Output written' build/report.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/report.log || true)"
grep -E "^!|undefined" build/report.log | sort -u | head
