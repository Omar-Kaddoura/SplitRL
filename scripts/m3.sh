#!/usr/bin/env bash
# Checkpoint M3 (DECISIONS.md N19): the three problems on bigger graphs, unattended (about 3-4 h, GPU).
#   check -> tests -> smoke runs
#   -> the three problems IN PARALLEL: fine-tune 75 min at 50-100 vertices from the best earlier
#      network, test there, then test that network as it is at 100-200 vertices
#   -> comparison table -> commit + push the results.
# Parallel: 3 runs at once if WSL has >= 12 GB RAM available, else 2 (set PARALLEL=1/2/3 to force).
# Needs (from the M2 and N18 runs on this machine): checkpoints/m2_warm/best.pt,
#   checkpoints/m1_splitonly_fromcevs/best.pt, checkpoints/m1_twoclub_fromcevs/best.pt
# Resumable: run it again; finished parts are skipped, an unfinished training continues from its last.pt.
# Start (from the repository root):  nohup bash scripts/m3.sh > results/m3_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "M3 bigger graphs" $$ 'results/m3_*.log' 'results/m3_*_curve.csv' &

push_results() {
  git add -f results/m3_*.csv results/m3_*.log results/m3_compare.md 2>/dev/null
  git commit -q -m "M3: three problems at 50-100 (fine-tuned) and 100-200 vertices (zero-shot) (N19)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
done_run() { [ -s "results/$1_summary.csv" ]; }

echo "== [$(stamp)] check + tests =="
for f in checkpoints/m2_warm/best.pt checkpoints/m1_splitonly_fromcevs/best.pt checkpoints/m1_twoclub_fromcevs/best.pt; do
  [ -f "$f" ] || fail "$f missing (start network for M3)"
done
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] smoke runs (tiny sets, 5 s ILP) =="
for P in cevs splitonly twoclub; do
  $PY -u -m experiments.train --config configs/m3_$P.json --name m3_smoke_$P --minutes 1 --eval-every 0.5 \
      --warmup 200 --val 3 --test 3 --exact-seconds 5 --fresh || fail "smoke $P"
  $PY -u -m experiments.train --config configs/m3_${P}_large.json --name m3_smoke_${P}_large --val 3 --test 3 \
      --exact-seconds 5 --fresh --test-only checkpoints/m3_smoke_$P/best.pt || fail "smoke $P large"
done
rm -rf checkpoints/m3_smoke_* results/m3_smoke_*
echo "SMOKE PASSED"

problem_run() {            # one problem: fine-tune + test at 50-100, then zero-shot at 100-200
  local P=$1
  done_run m3_$P || $PY -u -m experiments.train --config configs/m3_$P.json >> results/m3_$P.log 2>&1 \
    || { echo "[$(stamp)] FAILED: m3_$P (see results/m3_$P.log)"; return 1; }
  echo "[$(stamp)] m3_$P done"
  done_run m3_${P}_large || $PY -u -m experiments.train --config configs/m3_${P}_large.json \
      --test-only checkpoints/m3_$P/best.pt >> results/m3_${P}_large.log 2>&1 \
    || { echo "[$(stamp)] FAILED: m3_${P}_large (see results/m3_${P}_large.log)"; return 1; }
  echo "[$(stamp)] m3_${P}_large done"
}

if [ -z "${PARALLEL:-}" ]; then
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  PARALLEL=$([ "${avail:-0}" -ge 12 ] && echo 3 || echo 2)
  echo "[$(stamp)] RAM available ${avail} GB -> $PARALLEL runs in parallel"
fi

echo "== [$(stamp)] M3 runs (logs results/m3_<problem>.log and m3_<problem>_large.log) =="
pids=(); bad=0
for P in twoclub splitonly cevs; do        # slowest first
  problem_run $P &
  pids+=($!)
  while [ "$(jobs -rp | wc -l)" -gt "$PARALLEL" ]; do sleep 30; done   # heartbeat counts as one job
done
for pid in "${pids[@]}"; do wait "$pid" || bad=1; done
for P in cevs splitonly twoclub; do tail -4 results/m3_$P.log 2>/dev/null; tail -2 results/m3_${P}_large.log 2>/dev/null; done

echo "== [$(stamp)] comparison =="
$PY -m experiments.m3_compare > results/m3_compare.log 2>&1 || fail "comparison"
cat results/m3_compare.md

push_results
[ $bad -eq 0 ] || { echo "[$(stamp)] SOME RUNS FAILED (see above)"; exit 1; }
echo "ALL DONE [$(stamp)]"
