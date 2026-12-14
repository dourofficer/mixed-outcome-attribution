#!/bin/bash
# Build mil_slides.pdf from mil_slides.tex (twice for references/page counts).
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error mil_slides.tex >/dev/null || { grep -A6 "^!" build/mil_slides.log | head -40; exit 1; }
$TEX mil_slides.tex >/dev/null
cp build/mil_slides.pdf mil_slides.pdf
echo "== mil_slides: $(grep -E 'Output written' build/mil_slides.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/mil_slides.log || true)"
grep -E "^!|undefined|Warning" build/mil_slides.log | sort -u | head -20 || true
