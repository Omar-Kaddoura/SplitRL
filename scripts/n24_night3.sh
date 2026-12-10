#!/usr/bin/env bash
# N24, last part of the overnight pipeline (replaces the tail of n24_night2.sh, DECISIONS.md N24): the choice between
# checkpoints / margins / rounds now uses the mean per-graph cost ratio to the base player on the 6 validation graphs
# (every graph counts the same, as in the gaps of the test); round 1 was re-chosen by it from results/n24_b1_select.csv.
#   wait for the round-2 data -> train on rounds 1 + 2 (n24_b2) -> choose -> keep the better round on validation
#   -> test ONCE on the 32 held-out real graphs (results/n24.md).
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

say "round 1 re-chosen by the mean per-graph cost ratio on validation: $(cat checkpoints/n24_b1/best.json)"
while pgrep -f "[e]xperiments.n24_data" > /dev/null; do sleep 20; done
say "round-2 data done: $(states $D/b2 $D/b2big) labelled states"

OMP_NUM_THREADS=2 $PY -u -m experiments.n24_train --data $D/b1 $D/b1big $D/b2 $D/b2big --name n24_b2 --epochs 30 \
    --save-every 10 --loss huber --clip 30 --bias $BIAS > results/n24_train_b2.log 2>&1 || fail "training round 2"
grep -E "data:|epoch (0|10|20|30) " results/n24_train_b2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"
$PY -u -m experiments.n24_select --name n24_b2 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias $BIAS \
    > results/n24_select_b2.log 2>&1 || fail "selection round 2"
grep -E "chosen|delta" results/n24_select_b2.log | sed -E 's/^\[[0-9:]+\] //' | cut -c1-240 | tee -a "$P"

S1=$(field n24_b1 val_score); S2=$(field n24_b2 val_score)
R=$($PY -c "print('n24_b2' if $S2 <= $S1 else 'n24_b1')")
mkdir -p checkpoints/n24_api
cp checkpoints/$R/best.pt checkpoints/n24_api/best.pt
cp checkpoints/$R/best.json checkpoints/n24_api/best.json
say "final choice on validation: $R $(cat checkpoints/$R/best.json); round-1 score $S1, round-2 score $S2"

say "held-out test, once (results/n24_eval.log)"
$PY -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt --workers 14 --temp 1.0 \
    > results/n24_eval.log 2>&1 || fail "test"
sed -n '1,40p' results/n24.md | tee -a "$P"
say "ALL DONE"
