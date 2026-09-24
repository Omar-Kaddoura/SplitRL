#!/usr/bin/env bash
# Fetch and build the overlapping LFR benchmark (GPL-2, kept out of our code).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=third_party/lfr_ovp
COMMIT=30e328278a08bddb1f41f34b5f6bc63e81962d63
[ -d "$DIR" ] || git clone https://github.com/eXascaleInfolab/LFR-Benchmark_UndirWeightOvp "$DIR"
git -C "$DIR" checkout -q "$COMMIT"
make -C "$DIR"
echo "built $DIR/lfrbench_udwov"
