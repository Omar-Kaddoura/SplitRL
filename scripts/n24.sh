#!/usr/bin/env bash
# N24 (DECISIONS.md N24; paper Sec. "Rollout-based policy improvement", Algorithm 1, Table "real graphs"):
# SplitRL (CEVS) trained by approximate policy iteration with greedy rollouts on the TRAIN half of the PACE graphs.
#   round 1: states from the randomized base player (greedy with an add penalty, BIAS) on crops of the 21 data graphs,
#            labels = rollout costs -> train (n24_b1) -> choose epoch + margin on the 6 validation graphs
#   round 2: states from games of the chosen round-1 player, same labels -> train on rounds 1 + 2 (n24_b2) -> choose
#   -> keep the round with the lower mean cost ratio to the base player on validation (checkpoints/n24_api)
#   -> test ONCE on the 32 held-out real graphs -> results/n24.md, results/n24_test.csv.
# This is the pipeline that produced the paper's network: scripts/n24_night2.sh with the selection rule of
# scripts/n24_night3.sh (both kept as the record of the overnight run of 2026-12-06, results/n24_progress.log).
# One difference from that run: there, the round-2 states were collected with the round-1 player chosen by the
# earlier rule (lowest validation total: e10, delta 1); the rule then changed to the mean cost ratio, used here
# throughout. Data collection is time-bounded, so a rerun gives a similar, not identical, network; the shipped
# checkpoints/n24_api/best.pt is the network of the paper.
# Needs results/real_n21_cevs.csv (ILP references, from scripts/real.sh) and the PACE data. About 3 h, CPU (15 cores).
# Start (from the repository root):  nohup bash scripts/n24.sh > results/n24_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
BIAS=${BIAS:-"0.1 0 0"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=results/n24_progress.log
say() { echo "[$(date +%H:%M)] $*" | tee -a "$P"; }
fail() { say "FAILED at: $1"; exit 1; }
states() { $PY -c "import glob,pickle,sys; print(sum(len(pickle.load(open(f,'rb'))) for d in sys.argv[1:] for f in glob.glob(d+'/*.pkl')))" "$@"; }
field() { $PY -c "import json,sys; print(json.load(open('checkpoints/$1/best.json'))['$2'])"; }
D=checkpoints/n24_data

[ -f data/pace2021/pace-exact.csv ] || bash scripts/get_pace2021.sh || fail "PACE 2021 download"
[ -f results/real_n21_cevs.csv ] || fail "results/real_n21_cevs.csv missing (run scripts/real.sh with the N21 networks)"
$PY -m tests.test_n24 > /dev/null || fail "N24 tests"
$PY -m tests.test_problems > /dev/null || fail "plug-in tests"
say "base player = greedy with penalty (add, del, split) = ($BIAS) conflicts per vertex"

say "round-1 data with the base player (35 min; 9 processes crops 20-70, 6 processes crops 70-120)"
$PY -u -m experiments.n24_data --minutes 35 --workers 9 --size-min 20 --size-max 70 --seed 10 --bias $BIAS \
    --out $D/b1 > results/n24_data_b1.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 33 --workers 6 --size-min 70 --size-max 120 --seed 11 --labels 6 --bias $BIAS \
    --out $D/b1big > results/n24_data_b1big.log 2>&1 &
wait
say "round-1 data done: $(states $D/b1 $D/b1big) labelled states"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/b1 $D/b1big --name n24_b1 --epochs 30 --save-every 10 \
    --loss huber --clip 30 --bias $BIAS > results/n24_train_b1.log 2>&1 || fail "training round 1"
$PY -u -m experiments.n24_select --name n24_b1 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_b1.log 2>&1 || fail "selection round 1"
say "round 1 chosen: $(cat checkpoints/n24_b1/best.json)"
D1=$(field n24_b1 delta)

say "round-2 data: games of the chosen round-1 player (delta $D1, temp 1; 25 min)"
$PY -u -m experiments.n24_data --minutes 25 --workers 9 --size-min 20 --size-max 70 --seed 12 --round 2 --bias $BIAS \
    --ckpt checkpoints/n24_b1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 --out $D/b2 > results/n24_data_b2.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 23 --workers 6 --size-min 70 --size-max 120 --seed 13 --round 2 --labels 6 \
    --bias $BIAS --ckpt checkpoints/n24_b1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 --out $D/b2big \
    > results/n24_data_b2big.log 2>&1 &
wait
say "round-2 data done: $(states $D/b2 $D/b2big) labelled states"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/b1 $D/b1big $D/b2 $D/b2big --name n24_b2 --epochs 30 \
    --save-every 10 --loss huber --clip 30 --bias $BIAS > results/n24_train_b2.log 2>&1 || fail "training round 2"
$PY -u -m experiments.n24_select --name n24_b2 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_b2.log 2>&1 || fail "selection round 2"
say "round 2 chosen: $(cat checkpoints/n24_b2/best.json)"

S1=$(field n24_b1 val_score); S2=$(field n24_b2 val_score)
R=$($PY -c "print('n24_b2' if $S2 <= $S1 else 'n24_b1')")
mkdir -p checkpoints/n24_api
cp checkpoints/$R/best.pt checkpoints/n24_api/best.pt
cp checkpoints/$R/best.json checkpoints/n24_api/best.json
say "final choice on validation: $R (round-1 score $S1, round-2 score $S2)"

say "held-out test, once (results/n24_eval.log)"
$PY -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt --workers 14 --temp 1.0 \
    > results/n24_eval.log 2>&1 || fail "test"
sed -n '1,40p' results/n24.md | tee -a "$P"
say "ALL DONE"
