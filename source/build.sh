#!/bin/sh
# sh build.sh               the paper with three names on the title page: build/cayley-owner.pdf
# sh build.sh submission    the version with one name: build/cayley-submission.pdf
# sh build.sh figures       the thirteen figures alone: build/fig01.pdf ... build/fig13.pdf
cd "$(dirname "$0")" || exit 1
mkdir -p build
tex() {
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build -jobname="$1" "$2" > build/console.txt 2>&1 \
    || { tail -30 build/console.txt; echo "failed: $1"; exit 1; }
}
if [ "$1" = figures ]; then
  for n in 01 02 03 04 05 06 07 08 09 10 11 12 13; do tex "fig$n" '\def\figno{'"$n"'}\input{figure.tex}'; done
else
  v=${1:-owner}
  for run in 1 2 3; do tex "cayley-$v" '\def\cayversion{'"$v"'}\input{main.tex}'; done
  grep -a -E 'undefined|multiply|Rerun to get' "build/cayley-$v.log"
  grep -a 'Output written' "build/cayley-$v.log"
fi
