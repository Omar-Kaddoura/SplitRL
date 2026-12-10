#!/usr/bin/env bash
# One agent design, three problems (DECISIONS.md N18), unattended (about 5 h, GPU):
#   tests -> M0 for the new plug-ins (best play vs exact optimum on tiny graphs)
#   -> smoke runs -> M1 split-only and M1 2-club from random weights (60 min each)
#   -> the same two started from the CEVS M1 network (60 min each: transfer between problems)
#   -> comparison table -> commit + push the results.
# Network, DQN and training settings are those of CEVS M1 (configs/m1.json); only the plug-in changes.
# The from-CEVS runs need checkpoints/m1/best.pt (skipped with a note if it is missing).
# Resumable: run it again; finished runs are skipped, an unfinished one continues from its last.pt.
# Start (from the repository root):  nohup bash scripts/n18.sh > results/n18_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CEVS=checkpoints/m1/best.pt
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "N18 three problems" $$ 'results/n18_*.log' 'results/m0_plugins.log' 'results/m1_splitonly*.log' 'results/m1_twoclub*.log' &

push_results() {
  git add -f results/m0_plugins.* results/m1_splitonly* results/m1_twoclub* results/n18_* 2>/dev/null
  git commit -q -m "N18: split-only and 2-club plug-ins, M0 + M1 results (fresh and from CEVS)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
done_run() { [ -s "results/$1_summary.csv" ]; }

echo "== [$(stamp)] tests =="
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] M0 for the new plug-ins (log results/m0_plugins.log) =="
if ! grep -q "M0 twoclub" results/m0_plugins.log 2>/dev/null; then
  $PY -u -m experiments.m0_plugins --graphs 150 > results/m0_plugins.log 2>&1 || fail "M0 plug-ins"
fi
grep -E "M0 |checked|invalid|ABOVE|BELOW" results/m0_plugins.log

echo "== [$(stamp)] smoke runs =="
for P in splitonly twoclub; do
  $PY -u -m experiments.train --config configs/m1_$P.json --name m1_smoke_$P --minutes 1 --eval-every 0.5 \
      --warmup 200 --val 4 --test 4 --exact-seconds 5 --fresh || fail "smoke $P"
done
rm -rf checkpoints/m1_smoke_* results/m1_smoke_*
echo "SMOKE PASSED"

for P in splitonly twoclub; do
  echo "== [$(stamp)] M1 $P from random weights, 60 min (log results/m1_$P.log) =="
  done_run m1_$P || $PY -u -m experiments.train --config configs/m1_$P.json >> results/m1_$P.log 2>&1 || fail "M1 $P"
  tail -8 results/m1_$P.log
done

if [ -f "$CEVS" ]; then
  for P in splitonly twoclub; do
    echo "== [$(stamp)] M1 $P from the CEVS network, 60 min (log results/m1_${P}_fromcevs.log) =="
    done_run m1_${P}_fromcevs || $PY -u -m experiments.train --config configs/m1_$P.json --name m1_${P}_fromcevs \
        --init-from "$CEVS" >> results/m1_${P}_fromcevs.log 2>&1 || fail "M1 $P from CEVS"
    tail -8 results/m1_${P}_fromcevs.log
  done
else
  echo "[$(stamp)] $CEVS missing: from-CEVS runs skipped"
fi

echo "== [$(stamp)] comparison =="
$PY -m experiments.n18_compare > results/n18_compare.log 2>&1 || fail "comparison"
cat results/n18_compare.md

push_results
echo "ALL DONE [$(stamp)]"
