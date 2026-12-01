#!/usr/bin/env bash
# N21 (DECISIONS.md): SplitRL on bigger overlapping-cluster graphs, CEVS and 2-club, unattended (about 8 h, GPU).
#   check -> tests -> smoke runs
#   -> both problems IN PARALLEL: train 210 min at 60-120 vertices from the N20 network, test there
#      (best of 1 + 4 sampled runs), then test the same network at 120-200 vertices (best of 1 + 2)
#   -> comparison table -> commit + push the results.
# BLAS pinned to 1 thread per process (as N20). Two runs in parallel.
# Needs checkpoints/n20_cevs/best.pt and checkpoints/n20_twoclub/best.pt (from the N20 run on this machine).
# Resumable: run it again; finished parts are skipped, an unfinished training continues from its last.pt.
# Start (from direct_conflict_rl/):  nohup bash scripts/n21.sh > results/n21_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
echo "cores: $(nproc --all)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "N21 bigger graphs" $$ 'results/n21_*.log' 'results/n21_*_curve.csv' &

push_results() {
  git add -f results/n21_*.csv results/n21_*.log results/n21_compare.md 2>/dev/null
  git commit -q -m "N21: SplitRL on bigger overlapping-cluster graphs (60-120 trained, 120-200 not trained)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
done_run() { [ -s "results/$1_summary.csv" ]; }

echo "== [$(stamp)] check + tests =="
for P in cevs twoclub; do
  [ -f checkpoints/n20_$P/best.pt ] || fail "checkpoints/n20_$P/best.pt missing (start network)"
done
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] smoke runs (tiny sets, 5 s ILP) =="
for P in cevs twoclub; do
  $PY -u -m experiments.train --config configs/n21_$P.json --name n21_smoke_$P --minutes 1 --eval-every 0.5 \
      --warmup 200 --val 2 --test 2 --exact-seconds 5 --fresh || fail "smoke $P"
  $PY -u -m experiments.train --config configs/n21_${P}_big.json --name n21_smoke_${P}_big --val 2 --test 1 \
      --exact-seconds 5 --fresh --test-only checkpoints/n21_smoke_$P/best.pt || fail "smoke $P big"
done
rm -rf checkpoints/n21_smoke_* results/n21_smoke_*
echo "SMOKE PASSED"

problem_run() {            # one problem: train + test at 60-120, then the same network at 120-200
  local P=$1
  done_run n21_$P || $PY -u -m experiments.train --config configs/n21_$P.json >> results/n21_$P.log 2>&1 \
    || { echo "[$(stamp)] FAILED: n21_$P (see results/n21_$P.log)"; return 1; }
  echo "[$(stamp)] n21_$P done"
  done_run n21_${P}_big || $PY -u -m experiments.train --config configs/n21_${P}_big.json \
      --test-only checkpoints/n21_$P/best.pt >> results/n21_${P}_big.log 2>&1 \
    || { echo "[$(stamp)] FAILED: n21_${P}_big (see results/n21_${P}_big.log)"; return 1; }
  echo "[$(stamp)] n21_${P}_big done"
}

echo "== [$(stamp)] N21 runs in parallel (logs results/n21_<problem>.log and n21_<problem>_big.log) =="
problem_run twoclub & A=$!
problem_run cevs & B=$!
bad=0
wait $A || bad=1
wait $B || bad=1
for P in cevs twoclub; do tail -4 results/n21_$P.log 2>/dev/null; tail -2 results/n21_${P}_big.log 2>/dev/null; done

echo "== [$(stamp)] comparison =="
$PY -m experiments.n20_compare --prefix n21 --problems cevs,twoclub \
    --sizes "60-120 (trained),120-200 (not trained)" > results/n21_compare.log 2>&1 || fail "comparison"
cat results/n21_compare.md

push_results
[ $bad -eq 0 ] || { echo "[$(stamp)] SOME RUNS FAILED (see above)"; exit 1; }
echo "ALL DONE [$(stamp)]"
