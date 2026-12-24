#!/bin/bash
# Build writing_guide.pdf from writing_guide.tex (twice for cross-references).
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p build
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
$TEX -halt-on-error writing_guide.tex >/dev/null || { grep -A4 "^!" build/writing_guide.log | head -30; exit 1; }
$TEX writing_guide.tex >/dev/null
cp build/writing_guide.pdf writing_guide.pdf
echo "== writing_guide: $(grep -E 'Output written' build/writing_guide.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/writing_guide.log || true)"
grep -E "^!|undefined|Warning" build/writing_guide.log | sort -u | head -20 || true
