#!/bin/bash
# Build report.pdf: regenerate tables and figures from assets/experiments/, then compile report.tex twice.
# ASSETS=0 skips make_assets.py.
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
export UV_NO_SYNC=1
export MPLCONFIGDIR=/tmp/matplotlib_cache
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
grep -E "^!|undefined|Warning" build/report.log | sort -u | head -20
