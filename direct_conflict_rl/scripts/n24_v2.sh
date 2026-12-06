#!/usr/bin/env bash
# N24 v2 (DECISIONS.md N24): parallel-rollout labels = the cheaper finish of the base player (add penalty 0.1) and
# the in-game greedy, so the learned player can improve on both. Same steps as v1 (scripts/n24_night2.sh + 3):
#   round 1 data (40 min) -> train n24_p1 -> choose on validation; round 2 data from that player (22 min) -> train
#   n24_p2 -> choose; then the best of v1 (checkpoints/n24_api), n24_p1, n24_p2 on the 6 validation graphs.
#   Only if a v2 network wins on validation, it is tested on the 32 held-out graphs (results/n24_test2.md); the test
#   graphs were already used once for v1, which DECISIONS.md states.
# Start (from direct_conflict_rl/):  nohup bash scripts/n24_v2.sh > results/n24_v2_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
BIAS="0.1 0 0"
EXTRA="0 0 0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=results/n24_progress.log
say() { echo "[$(date +%H:%M)] $*" | tee -a "$P"; }
fail() { say "FAILED at: $1"; exit 1; }
states() { $PY -c "import glob,pickle,sys; print(sum(len(pickle.load(open(f,'rb'))) for d in sys.argv[1:] for f in glob.glob(d+'/*.pkl')))" "$@"; }
field() { $PY -c "import json,sys; print(json.load(open('checkpoints/$1/best.json'))['$2'])"; }
D=checkpoints/n24_data

$PY -m tests.test_n24 > /dev/null || fail "N24 tests"
say "v2: labels = cheaper finish of the base player (add penalty 0.1) and the in-game greedy (parallel rollout)"
$PY -u -m experiments.n24_data --minutes 40 --workers 9 --size-min 20 --size-max 70 --seed 20 --bias $BIAS \
    --extra-bias $EXTRA --out $D/p1 > results/n24_data_p1.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 38 --workers 6 --size-min 70 --size-max 120 --seed 21 --labels 6 --bias $BIAS \
    --extra-bias $EXTRA --out $D/p1big > results/n24_data_p1big.log 2>&1 &
wait
say "v2 round-1 data done: $(states $D/p1 $D/p1big) labelled states"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/p1 $D/p1big --name n24_p1 --epochs 30 --save-every 10 \
    --loss huber --clip 30 --bias $BIAS > results/n24_train_p1.log 2>&1 || fail "v2 training round 1"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_p1.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_p1 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_p1.log 2>&1 || fail "v2 selection round 1"
grep -E "chosen" results/n24_select_p1.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
D1=$(field n24_p1 delta)

$PY -u -m experiments.n24_data --minutes 22 --workers 9 --size-min 20 --size-max 70 --seed 22 --round 2 --bias $BIAS \
    --extra-bias $EXTRA --ckpt checkpoints/n24_p1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 --out $D/p2 \
    > results/n24_data_p2.log 2>&1 &
$PY -u -m experiments.n24_data --minutes 20 --workers 6 --size-min 70 --size-max 120 --seed 23 --round 2 --labels 6 \
    --bias $BIAS --extra-bias $EXTRA --ckpt checkpoints/n24_p1/best.pt --delta "$D1" --temp 1.0 --deviate 0.05 \
    --out $D/p2big > results/n24_data_p2big.log 2>&1 &
wait
say "v2 round-2 data done: $(states $D/p2 $D/p2big) labelled states"
OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/p1 $D/p1big $D/p2 $D/p2big --name n24_p2 --epochs 30 \
    --save-every 10 --loss huber --clip 30 --bias $BIAS > results/n24_train_p2.log 2>&1 || fail "v2 training round 2"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_p2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_p2 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_p2.log 2>&1 || fail "v2 selection round 2"
grep -E "chosen" results/n24_select_p2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"

S0=$(field n24_api val_score); S1=$(field n24_p1 val_score); S2=$(field n24_p2 val_score)
R=$($PY -c "s = {'n24_api': $S0, 'n24_p1': $S1, 'n24_p2': $S2}; print(min(s, key=lambda k: (s[k], k != 'n24_api')))")
say "validation mean cost / base: v1 $S0, v2 round 1 $S1, v2 round 2 $S2 -> $R"
if [ "$R" = "n24_api" ]; then
    say "v1 stays the final network (no second test). ALL DONE"
    exit 0
fi
mkdir -p checkpoints/n24_v2final
cp checkpoints/$R/best.pt checkpoints/n24_v2final/best.pt
cp checkpoints/$R/best.json checkpoints/n24_v2final/best.json
say "held-out test of v2 ($R; results/n24_test2.md)"
$PY -u -m experiments.n24_eval --ckpt checkpoints/n24_v2final/best.pt --workers 14 --temp 1.0 --tag test2 \
    --title "N24 v2: SplitRL trained on parallel-rollout labels, held-out real graphs" \
    > results/n24_eval2.log 2>&1 || fail "v2 test"
sed -n '1,30p' results/n24_test2.md | tee -a "$P"
say "ALL DONE"
