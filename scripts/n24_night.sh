#!/usr/bin/env bash
# N24 overnight pipeline (DECISIONS.md N24), after the round-1 data processes were started:
#   wait for round-1 data -> train (n24_r1) -> choose checkpoint + deviation margin on the 6 validation graphs
#   -> round-2 data: games of the chosen round-1 player, labels again by greedy rollouts
#   -> train on rounds 1 + 2 (n24_r2) -> choose again -> keep the round with the lower validation total
#   -> test ONCE on the 32 held-out real graphs (experiments.n24_eval) -> results/n24.md.
# The test graphs are not used before the last step. Commit / push afterwards (by hand).
# Start (from the repository root):  nohup bash scripts/n24_night.sh > results/n24_night.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=results/n24_progress.log
say() { echo "[$(date +%H:%M)] $*" | tee -a "$P"; }
fail() { say "FAILED at: $1"; exit 1; }
states() { $PY -c "import glob,pickle,sys; print(sum(len(pickle.load(open(f,'rb'))) for d in sys.argv[1:] for f in glob.glob(d+'/*.pkl')))" "$@"; }
delta_of() { $PY -c "import json; print(json.load(open('checkpoints/$1/best.json'))['delta'])"; }
total_of() { $PY -c "import json; print(json.load(open('checkpoints/$1/best.json'))['val_total'])"; }

while pgrep -f "[e]xperiments.n24_data" > /dev/null; do sleep 30; done
say "round-1 data done: $(states checkpoints/n24_data/r1 checkpoints/n24_data/r1b) labelled states"

say "training round 1 (results/n24_train_r1.log)"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data checkpoints/n24_data/r1 checkpoints/n24_data/r1b \
    --name n24_r1 --epochs 30 --save-every 10 > results/n24_train_r1.log 2>&1 || fail "training round 1"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_r1.log | cut -c1-220 | tee -a "$P"

say "choosing checkpoint + margin on the validation graphs (results/n24_select_r1.log)"
$PY -u -m experiments.n24_select --name n24_r1 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 \
    > results/n24_select_r1.log 2>&1 || fail "selection round 1"
grep -E "validation graphs|chosen|delta" results/n24_select_r1.log | cut -c1-220 | tee -a "$P"
D1=$(delta_of n24_r1)

say "round-2 data: games of the chosen round-1 player (delta $D1, temp 1), 40 min"
$PY -u -m experiments.n24_data --minutes 40 --workers 11 --size-min 20 --size-max 70 --seed 2 --round 2 \
    --ckpt checkpoints/n24_r1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 \
    --out checkpoints/n24_data/r2 > results/n24_data_r2a.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 38 --workers 4 --size-min 60 --size-max 110 --seed 3 --round 2 --labels 15 \
    --ckpt checkpoints/n24_r1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 \
    --out checkpoints/n24_data/r2b > results/n24_data_r2b.log 2>&1 &
wait
say "round-2 data done: $(states checkpoints/n24_data/r2 checkpoints/n24_data/r2b) labelled states"

say "training round 2 on rounds 1 + 2 (results/n24_train_r2.log)"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data checkpoints/n24_data/r1 checkpoints/n24_data/r1b \
    checkpoints/n24_data/r2 checkpoints/n24_data/r2b --name n24_r2 --epochs 30 --save-every 10 \
    > results/n24_train_r2.log 2>&1 || fail "training round 2"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_r2.log | cut -c1-220 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_r2 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 \
    > results/n24_select_r2.log 2>&1 || fail "selection round 2"
grep -E "chosen|delta" results/n24_select_r2.log | cut -c1-220 | tee -a "$P"

T1=$(total_of n24_r1); T2=$(total_of n24_r2)
if [ "$T2" -le "$T1" ]; then R=n24_r2; else R=n24_r1; fi
mkdir -p checkpoints/n24_api
cp checkpoints/$R/best.pt checkpoints/n24_api/best.pt
cp checkpoints/$R/best.json checkpoints/n24_api/best.json
say "final choice on validation: $R ($(cat checkpoints/$R/best.json)); round-1 total $T1, round-2 total $T2"

say "held-out test, once (results/n24_eval.log)"
$PY -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt --workers 13 --temp 1.0 \
    > results/n24_eval.log 2>&1 || fail "test"
sed -n '1,30p' results/n24.md | tee -a "$P"
say "ALL DONE"
