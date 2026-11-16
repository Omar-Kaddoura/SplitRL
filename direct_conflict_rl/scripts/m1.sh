#!/usr/bin/env bash
# Checkpoint M1 of the direct game (DECISIONS.md N16), unattended (about 1.5 h, GPU if present):
#   tests -> smoke run (about 3 min) -> 60 min training + test -> commit + push the results.
# Resumable: run it again and training continues from checkpoints/m1/last.pt.
# Start (from direct_conflict_rl/):  nohup bash scripts/m1.sh > results/m1_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "direct game M1" $$ 'results/m1_*.log' 'results/m1_curve.csv' &

push_results() {
  git add -f results/m1_*.csv results/m1_*.log 2>/dev/null
  git commit -q -m "Direct game M1: training + test results (N16)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] tests =="
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch missing (see requirements-rl.txt)"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] smoke run =="
$PY -u -m experiments.train_m1 --name m1_smoke --minutes 2 --eval-every 1 --warmup 300 --val 8 --test 8 --fresh \
  || fail "smoke run"
rm -rf checkpoints/m1_smoke results/m1_smoke_*
echo "SMOKE PASSED"

echo "== [$(stamp)] training + test (log results/m1_train.log) =="
$PY -u -m experiments.train_m1 >> results/m1_train.log 2>&1 || fail "training"
tail -20 results/m1_train.log

push_results
echo "ALL DONE [$(stamp)]"
