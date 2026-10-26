#!/usr/bin/env bash
# Phase 3, problem 3, P3s-M1 (DECISIONS.md D60), runs unattended (about 9 h):
#   tests -> split-only step speed -> smoke run (about 10 min) -> 6 h training -> evaluation
#   -> commit + push the results (also if a stage fails, with the logs).
# Resumable: run it again and finished training/evaluated graphs are skipped.
# Start:  nohup bash scripts/splitonly_m1.sh > results/splitonly_m1_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

push_results() {
  git add results/splitonly_m1* 2>/dev/null; git add -f results/splitonly_m1*.log 2>/dev/null
  git commit -q -m "P3s-M1: split-only training + evaluation results (D60)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] tests =="
$PY -m tests.test_splitonly_env || fail "split-only game tests"
$PY -m tests.test_env && $PY -m tests.test_rl_agent && $PY -m tests.test_twoclub_env || fail "CEVS / 2-club / agent tests"

echo "== [$(stamp)] split-only step speed =="
$PY -m experiments.env_speed splitonly > results/splitonly_m1_env_speed.txt 2>&1 || fail "env speed"
cat results/splitonly_m1_env_speed.txt

echo "== [$(stamp)] smoke run =="
$PY -u -m experiments.train_rl --config configs/rl_splitonly.json --name splitonly_smoke --minutes 8 \
  --eval-every 0.5 --warmup 500 --fresh || fail "smoke training"
$PY -u -m experiments.eval_splitonly --name splitonly_smoke --out splitonly_smoke --limit 2 || fail "smoke evaluation"
rm -rf checkpoints/splitonly_smoke results/splitonly_smoke_curve.csv results/splitonly_smoke_eval.csv results/splitonly_smoke_summary.csv
echo "SMOKE PASSED"

echo "== [$(stamp)] training (6 h; log results/splitonly_m1_train.log) =="
$PY -u -m experiments.train_rl --config configs/rl_splitonly.json >> results/splitonly_m1_train.log 2>&1 || fail "training"
tail -3 results/splitonly_m1_train.log

echo "== [$(stamp)] evaluation (log results/splitonly_m1_evaluation.log) =="
$PY -u -m experiments.eval_splitonly >> results/splitonly_m1_evaluation.log 2>&1 || fail "evaluation"
tail -40 results/splitonly_m1_evaluation.log

push_results
echo "ALL DONE [$(stamp)]"
