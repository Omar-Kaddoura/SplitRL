#!/usr/bin/env bash
# N24, second pipeline (DECISIONS.md N24): the base player is the greedy with an add penalty (BIAS, tuned on the
# train half, results/n24_penalty_tuning.log), because the in-game greedy hits the budget on dense real graphs.
#   round 1: rollout labels with the base player on crops of the 21 data graphs (35 min) -> train (n24_b1)
#            -> choose checkpoint + margin on the 6 validation graphs
#   round 2: states from games of the chosen round-1 player, same labels (25 min) -> train on both (n24_b2) -> choose
#   -> keep the round with the lower validation total -> test ONCE on the 32 held-out real graphs (results/n24.md).
# Start (from the repository root):  BIAS="0.1 0 0" nohup bash scripts/n24_night2.sh > results/n24_night2.log 2>&1 &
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

$PY -m tests.test_n24 > /dev/null || fail "N24 tests"
say "pipeline 2: base player = greedy with penalty (add, del, split) = ($BIAS) conflicts per vertex"

say "round-1 data with the base player (35 min; 9 processes crops 20-70, 6 processes crops 70-120)"
$PY -u -m experiments.n24_data --minutes 35 --workers 9 --size-min 20 --size-max 70 --seed 10 --bias $BIAS \
    --out $D/b1 > results/n24_data_b1.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 33 --workers 6 --size-min 70 --size-max 120 --seed 11 --labels 6 --bias $BIAS \
    --out $D/b1big > results/n24_data_b1big.log 2>&1 &
wait
say "round-1 data done: $(states $D/b1 $D/b1big) labelled states"

OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/b1 $D/b1big --name n24_b1 --epochs 30 --save-every 10 \
    --loss huber --clip 30 --bias $BIAS > results/n24_train_b1.log 2>&1 || fail "training round 1"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_b1.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_b1 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_b1.log 2>&1 || fail "selection round 1"
grep -E "validation graphs|chosen|delta" results/n24_select_b1.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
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
grep -E "data:|epoch (0|10|20|30) " results/n24_train_b2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_b2 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_b2.log 2>&1 || fail "selection round 2"
grep -E "chosen|delta" results/n24_select_b2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"

T1=$(field n24_b1 val_total); T2=$(field n24_b2 val_total)
if [ "$T2" -le "$T1" ]; then R=n24_b2; else R=n24_b1; fi
mkdir -p checkpoints/n24_api
cp checkpoints/$R/best.pt checkpoints/n24_api/best.pt
cp checkpoints/$R/best.json checkpoints/n24_api/best.json
say "final choice on validation: $R $(cat checkpoints/$R/best.json); round-1 total $T1, round-2 total $T2"

say "held-out test, once (results/n24_eval.log)"
$PY -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt --workers 14 --temp 1.0 \
    > results/n24_eval.log 2>&1 || fail "test"
sed -n '1,40p' results/n24.md | tee -a "$P"
say "ALL DONE"
