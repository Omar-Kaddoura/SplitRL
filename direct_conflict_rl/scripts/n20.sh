#!/usr/bin/env bash
# N20 (DECISIONS.md): one graph condition for all three problems, unattended (about 6 h, GPU).
#   check -> tests -> M0 re-check of split-only with the safe reduction -> smoke runs
#   -> the three problems IN PARALLEL: train 240 min at 30-60 vertices on overlapping-cluster
#      graphs from the M3 network, test there (best of 1 + 8 sampled runs), then test the same
#      network at 60-120 vertices (best of 1 + 4)
#   -> comparison table -> commit + push the results.
# BLAS is pinned to 1 thread per process: with 3 runs, numpy's default (a thread per core in every
# process) oversubscribes the CPU (likely why M3 ran at load 12 and so few steps).
# Parallel: 3 runs if >= 8 cores and >= 12 GB RAM available, else 2 (PARALLEL=1/2/3 forces it).
# Needs checkpoints/m3_{cevs,splitonly,twoclub}/best.pt (from the M3 run on this machine).
# Resumable: run it again; finished parts are skipped, an unfinished training continues from its last.pt.
# Start (from direct_conflict_rl/):  nohup bash scripts/n20.sh > results/n20_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "N20 overlapping clusters" $$ 'results/n20_*.log' 'results/n20_*_curve.csv' &

push_results() {
  git add -f results/n20_*.csv results/n20_*.log results/n20_compare.md results/m0_plugins_n20.* 2>/dev/null
  git commit -q -m "N20: three problems on overlapping-cluster graphs (30-60 trained, 60-120 not trained)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
done_run() { [ -s "results/$1_summary.csv" ]; }

echo "== [$(stamp)] check + tests =="
for P in cevs splitonly twoclub; do
  [ -f checkpoints/m3_$P/best.pt ] || fail "checkpoints/m3_$P/best.pt missing (start network)"
done
echo "cores: $(nproc)"
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] M0 re-check: split-only with the safe reduction (log results/m0_plugins_n20.log) =="
if ! grep -q "M0 splitonly" results/m0_plugins_n20.log 2>/dev/null; then
  $PY -u -m experiments.m0_plugins --graphs 80 --out m0_plugins_n20.csv --problems splitonly \
      > results/m0_plugins_n20.log 2>&1 || fail "M0 split-only re-check"
fi
grep -E "M0 |checked|invalid|ABOVE|BELOW" results/m0_plugins_n20.log
grep -q "M0 splitonly PASSED" results/m0_plugins_n20.log || fail "M0 split-only re-check did not pass"

echo "== [$(stamp)] smoke runs (tiny sets, 5 s ILP) =="
for P in cevs splitonly twoclub; do
  $PY -u -m experiments.train --config configs/n20_$P.json --name n20_smoke_$P --minutes 1 --eval-every 0.5 \
      --warmup 200 --val 3 --test 3 --exact-seconds 5 --fresh || fail "smoke $P"
  $PY -u -m experiments.train --config configs/n20_${P}_big.json --name n20_smoke_${P}_big --val 3 --test 2 \
      --exact-seconds 5 --fresh --test-only checkpoints/n20_smoke_$P/best.pt || fail "smoke $P big"
done
rm -rf checkpoints/n20_smoke_* results/n20_smoke_*
echo "SMOKE PASSED"

problem_run() {            # one problem: train + test at 30-60, then the same network at 60-120
  local P=$1
  done_run n20_$P || $PY -u -m experiments.train --config configs/n20_$P.json >> results/n20_$P.log 2>&1 \
    || { echo "[$(stamp)] FAILED: n20_$P (see results/n20_$P.log)"; return 1; }
  echo "[$(stamp)] n20_$P done"
  done_run n20_${P}_big || $PY -u -m experiments.train --config configs/n20_${P}_big.json \
      --test-only checkpoints/n20_$P/best.pt >> results/n20_${P}_big.log 2>&1 \
    || { echo "[$(stamp)] FAILED: n20_${P}_big (see results/n20_${P}_big.log)"; return 1; }
  echo "[$(stamp)] n20_${P}_big done"
}

if [ -z "${PARALLEL:-}" ]; then
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  PARALLEL=$([ "${avail:-0}" -ge 12 ] && [ "$(nproc)" -ge 8 ] && echo 3 || echo 2)
  echo "[$(stamp)] RAM available ${avail} GB, $(nproc) cores -> $PARALLEL runs in parallel"
fi

echo "== [$(stamp)] N20 runs (logs results/n20_<problem>.log and n20_<problem>_big.log) =="
pids=(); bad=0
for P in splitonly twoclub cevs; do        # slowest first
  problem_run $P &
  pids+=($!)
  while [ "$(jobs -rp | wc -l)" -gt "$PARALLEL" ]; do sleep 30; done   # the heartbeat counts as one job
done
for pid in "${pids[@]}"; do wait "$pid" || bad=1; done
for P in cevs splitonly twoclub; do tail -4 results/n20_$P.log 2>/dev/null; tail -2 results/n20_${P}_big.log 2>/dev/null; done

echo "== [$(stamp)] comparison =="
$PY -m experiments.n20_compare > results/n20_compare.log 2>&1 || fail "comparison"
cat results/n20_compare.md

push_results
[ $bad -eq 0 ] || { echo "[$(stamp)] SOME RUNS FAILED (see above)"; exit 1; }
echo "ALL DONE [$(stamp)]"
