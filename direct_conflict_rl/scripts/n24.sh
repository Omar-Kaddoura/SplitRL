#!/usr/bin/env bash
# N24 (DECISIONS.md): SplitRL trained by approximate policy iteration with greedy rollouts on the real graphs.
#   tests -> round-1 rollout-labelled data on crops of the 21 data graphs of the train half (50 min, 14 processes)
#   -> scripts/n24_night.sh: train, choose checkpoint + margin on the 6 validation graphs, round-2 data from the
#      learned player, train again, choose, test once on the 32 held-out real graphs (results/n24.md).
# Same steps as the overnight run of 2026-12-06 (results/n24_progress.log). About 4 h.
# Start (from direct_conflict_rl/):  nohup bash scripts/n24.sh > results/n24_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fail() { echo "[$(date +%H:%M)] FAILED at: $1"; exit 1; }

$PY -m tests.test_n24 || fail "N24 tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -u -m experiments.n24_data --minutes 50 --workers 11 --size-min 20 --size-max 70 --seed 0 \
    --out checkpoints/n24_data/r1 > results/n24_data_r1a.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 48 --workers 3 --size-min 60 --size-max 110 --seed 1 --labels 15 \
    --out checkpoints/n24_data/r1b > results/n24_data_r1b.log 2>&1 &
sleep 5
bash scripts/n24_night.sh || fail "n24_night.sh"
echo "ALL DONE"
