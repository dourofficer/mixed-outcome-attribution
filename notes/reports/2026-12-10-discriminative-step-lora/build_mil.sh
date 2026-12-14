#!/bin/bash
# Build mil_controlled_report.pdf from mil_controlled_report.tex (twice for references).
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error mil_controlled_report.tex >/dev/null || { grep -A4 "^!" build/mil_controlled_report.log | head -30; exit 1; }
$TEX mil_controlled_report.tex >/dev/null
cp build/mil_controlled_report.pdf mil_controlled_report.pdf
echo "== mil_controlled_report: $(grep -E 'Output written' build/mil_controlled_report.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/mil_controlled_report.log || true)"
grep -E "^!|undefined|Warning" build/mil_controlled_report.log | sort -u | head -20 || true
