#!/usr/bin/env bash
# Download the PACE 2021 Cluster Editing exact-track instances (200 .gr files,
# about 13 MB) into data/pace2021/ at a pinned commit. Data stays out of git.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=data/pace2021
COMMIT=67f5df368c400f15fa2527ea1eb48ac1bd6a2d7a
if [ ! -d "$DIR/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/PACE-challenge/Cluster-Editing-PACE-2021-instances "$DIR"
fi
git -C "$DIR" sparse-checkout set exact
git -C "$DIR" checkout -q "$COMMIT"
git -C "$DIR" show "$COMMIT":pace-exact.csv > "$DIR/pace-exact.csv"
echo "$(ls "$DIR"/exact/*.gr | wc -l) instances in $DIR/exact"
