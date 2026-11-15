#!/usr/bin/env bash
# Overnight run after D47 (see D48). Resumable: if it stops, run it again.
#  1. bigger graphs (ER 60-100 nodes) with the trained agents m2 (A) and m2b (B)
#  2. Version B trained 5 h longer, on a COPY (m2b_long), so m2b stays as it is
#  3. m2b_long evaluated on the same 115 M2 test graphs
#  4. comparisons
set -e
cd "$(dirname "$0")/.."
echo "== 1/4 bigger graphs: agents m2 and m2b [$(date +%H:%M)] =="
python3 -u -m experiments.eval_large
echo "== 2/4 Version B, 5 more hours of training (m2b_long) [$(date +%H:%M)] =="
if [ ! -d checkpoints/m2b_long ]; then
  cp -r checkpoints/m2b checkpoints/m2b_long
  cp results/m2b_curve.csv results/m2b_long_curve.csv
fi
python3 -u -m experiments.train_rl --config configs/rl_m2b.json --name m2b_long --minutes 480 --eps-decay-minutes 90
echo "== 3/4 evaluate m2b_long on the 115 M2 test graphs [$(date +%H:%M)] =="
python3 -u -m experiments.eval_m2 --config configs/rl_m2b.json --name m2b_long
echo "== 4/4 compare [$(date +%H:%M)] =="
echo "-- Version B 3 h (m2b) vs 8 h (m2b_long) --"
python3 -m experiments.compare_runs m2b m2b_long
echo "-- Version A (m2) vs Version B 8 h (m2b_long) --"
python3 -m experiments.compare_runs m2 m2b_long
echo "ALL DONE [$(date +%H:%M)]"
