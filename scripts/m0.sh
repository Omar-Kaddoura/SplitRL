#!/usr/bin/env bash
# Checkpoint M0 of the direct game (DECISIONS.md N10), unattended, CPU only (about 1-2 h):
#   tests -> smoke runs -> completeness (best play vs exact optimum on tiny graphs)
#   -> rollouts (random / greedy / GHCEVS / optimum) -> commit + push the results.
# Resumable: run it again and finished graphs are skipped.
# Start (from the repository root):  nohup bash scripts/m0.sh > results/m0_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "direct game M0" $$ 'results/m0_*.log' &

push_results() {
  git add -f results/m0_*.csv results/m0_*.log 2>/dev/null
  git commit -q -m "Direct game M0: completeness + rollout results (N10)" -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] tests =="
$PY -m tests.test_env || fail "game tests"

echo "== [$(stamp)] smoke runs =="
rm -f results/smoke_*.csv
$PY -u -m experiments.m0_completeness --limit 30 --out results/smoke_completeness.csv || fail "completeness smoke"
$PY -u -m experiments.m0_rollouts --limit 3 --out results/smoke_rollouts.csv || fail "rollouts smoke"
rm -f results/smoke_*.csv
echo "SMOKE PASSED"

echo "== [$(stamp)] completeness (log results/m0_completeness.log) =="
$PY -u -m experiments.m0_completeness >> results/m0_completeness.log 2>&1 || fail "completeness"
tail -25 results/m0_completeness.log

echo "== [$(stamp)] rollouts (log results/m0_rollouts.log) =="
$PY -u -m experiments.m0_rollouts >> results/m0_rollouts.log 2>&1 || fail "rollouts"
tail -25 results/m0_rollouts.log

push_results
echo "ALL DONE [$(stamp)]"
