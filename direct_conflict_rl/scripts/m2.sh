#!/usr/bin/env bash
# Checkpoint M2 of the direct game (DECISIONS.md N17), unattended (about 7-8 h, GPU):
#   check -> tests -> smoke runs -> fixed graph sets (ILP, cached)
#   -> zero-shot: the M1 network as it is
#   -> fresh: 180 min from random weights
#   -> warm: 180 min from the M1 network weights (same graphs, same settings)
#   -> comparison table -> commit + push the results.
# Needs checkpoints/m1/best.pt from the M1 run on this machine.
# Resumable: run it again; finished arms are skipped, an unfinished arm continues from its last.pt.
# Start (from direct_conflict_rl/):  nohup bash scripts/m2.sh > results/m2_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
M1=checkpoints/m1/best.pt
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "direct game M2" $$ 'results/m2_*.log' 'results/m2_*_curve.csv' &

push_results() {
  git add -f results/m2_*.csv results/m2_*.log results/m2_compare.md 2>/dev/null
  git commit -q -m "Direct game M2: fresh vs warm start vs zero-shot results (N17)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
done_arm() { [ -s "results/m2_$1_summary.csv" ]; }

echo "== [$(stamp)] check + tests =="
[ -f "$M1" ] || fail "$M1 missing (the M1 network is needed for the warm and zero-shot arms)"
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing (see requirements-rl.txt)"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] smoke runs (fresh, warm, zero-shot; tiny sets, 5 s ILP) =="
SMOKE="--config configs/m2.json --minutes 2 --eval-every 1 --warmup 300 --val 4 --test 4 --exact-seconds 5"
$PY -u -m experiments.train $SMOKE --name m2_smoke_fresh --fresh || fail "smoke fresh"
$PY -u -m experiments.train $SMOKE --name m2_smoke_warm --fresh --init-from "$M1" || fail "smoke warm"
$PY -u -m experiments.train $SMOKE --name m2_smoke_zero --fresh --test-only "$M1" || fail "smoke zero-shot"
rm -rf checkpoints/m2_smoke_* results/m2_smoke_*
echo "SMOKE PASSED"

echo "== [$(stamp)] zero-shot: M1 network on the M2 test set (builds + caches the test set) =="
done_arm zeroshot || $PY -u -m experiments.train --config configs/m2.json --name m2_zeroshot --test-only "$M1" \
  >> results/m2_zeroshot.log 2>&1 || fail "zero-shot"
tail -8 results/m2_zeroshot.log

echo "== [$(stamp)] fresh: random weights, 180 min (log results/m2_fresh.log) =="
done_arm fresh || $PY -u -m experiments.train --config configs/m2.json --name m2_fresh \
  >> results/m2_fresh.log 2>&1 || fail "fresh arm"
tail -8 results/m2_fresh.log

echo "== [$(stamp)] warm: from the M1 weights, 180 min (log results/m2_warm.log) =="
done_arm warm || $PY -u -m experiments.train --config configs/m2.json --name m2_warm --init-from "$M1" \
  >> results/m2_warm.log 2>&1 || fail "warm arm"
tail -8 results/m2_warm.log

echo "== [$(stamp)] comparison =="
$PY -m experiments.m2_compare || fail "comparison"

push_results
echo "ALL DONE [$(stamp)]"
