#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1
REPO_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$REPO_DIR/build" "$REPO_DIR/figures"
cd "$REPO_DIR"
python3 generate_figures.py
tectonic --keep-logs --keep-intermediates --outdir build main.tex
cp build/main.bbl "$REPO_DIR/main.bbl"
cp build/main.pdf "$REPO_DIR/main.pdf"
python3 package_arxiv.py
python3 verify_paper.py
printf '%s\n' "Built and verified: $REPO_DIR/main.pdf and $REPO_DIR/arxiv_submission.tar.gz"
