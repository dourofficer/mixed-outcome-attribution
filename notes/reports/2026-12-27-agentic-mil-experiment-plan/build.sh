#!/bin/bash
# Build report.pdf from report.tex (twice for cross-references).
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error report.tex >/dev/null || { grep -A4 "^!" build/report.log | head -30; exit 1; }
$TEX report.tex >/dev/null
cp build/report.pdf report.pdf
echo "== report: $(grep -E 'Output written' build/report.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/report.log || true)"
grep -E "^!|undefined|Warning" build/report.log | sort -u | head -20 || true
