#!/bin/sh
# sh build.sh               the article with three names: build/article-owner.pdf
# sh build.sh submission    the version with one name: build/article-submission.pdf
cd "$(dirname "$0")" || exit 1
mkdir -p build
v=${1:-owner}
for run in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build -jobname="article-$v" \
    '\def\cayversion{'"$v"'}\input{article.tex}' > build/console.txt 2>&1 || { tail -30 build/console.txt; exit 1; }
done
grep -a -E 'undefined|multiply|Rerun to get' "build/article-$v.log"
grep -a 'Output written' "build/article-$v.log"
