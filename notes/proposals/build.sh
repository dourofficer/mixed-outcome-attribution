#!/bin/bash
# Build the documents of notes/proposals/: <name>.tex -> <name>.pdf (pdflatex + bibtex). Aux files go to build/.
# Usage: ./build.sh            every .tex in this folder
#        ./build.sh <name>...  only the named documents (without .tex)
set -e
export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH
cd "$(dirname "$0")"
mkdir -p build
if [ $# -gt 0 ]; then DOCS="$*"; else DOCS="$(ls *.tex | sed 's/\.tex$//')"; fi
TEX="pdflatex -interaction=nonstopmode -output-directory=build"
for N in $DOCS; do
  $TEX -halt-on-error $N.tex >/dev/null || { grep -A3 "^!" build/$N.log | head -30; exit 1; }
  BIBINPUTS=.: bibtex build/$N >/dev/null || true
  $TEX $N.tex >/dev/null
  $TEX $N.tex >/dev/null
  cp build/$N.pdf $N.pdf
  echo "== $N: $(grep -E 'Output written' build/$N.log | sed 's/.*(//;s/).*//'), overfull boxes: $(grep -c Overfull build/$N.log || true)"
  grep -E "^!|undefined" build/$N.log | sort -u | head
done
