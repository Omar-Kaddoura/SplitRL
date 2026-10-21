#!/usr/bin/env bash
# Phase 3, P3-M1 (DECISIONS.md D58), runs unattended (about 8 h):
#   tests -> 2-club step speed -> smoke run (about 10 min) -> 6 h training -> evaluation
#   -> commit + push the results (also if a stage fails, with the logs).
# Resumable: run it again and finished training/evaluated graphs are skipped.
# Start:  nohup bash scripts/twoclub_m1.sh > results/twoclub_m1_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

push_results() {
  git add results/twoclub_m1* 2>/dev/null
  git commit -q -m "P3-M1: 2-club training + evaluation results (D58)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] tests =="
$PY -m tests.test_twoclub_env || fail "2-club game tests"
$PY -m tests.test_env && $PY -m tests.test_rl_agent && $PY -m tests.test_twoclub || fail "CEVS / agent tests"

echo "== [$(stamp)] 2-club step speed (after the D58 speed-up) =="
$PY -m experiments.env_speed twoclub > results/twoclub_m1_env_speed.txt 2>&1 || fail "env speed"
cat results/twoclub_m1_env_speed.txt

echo "== [$(stamp)] smoke run =="
$PY -u -m experiments.train_rl --config configs/rl_2club.json --name twoclub_smoke --minutes 8 \
  --eval-every 0.5 --warmup 500 --fresh || fail "smoke training"
$PY -u -m experiments.eval_2club --name twoclub_smoke --out twoclub_smoke --limit 2 || fail "smoke evaluation"
rm -rf checkpoints/twoclub_smoke results/twoclub_smoke_curve.csv results/twoclub_smoke_eval.csv results/twoclub_smoke_summary.csv
echo "SMOKE PASSED"

echo "== [$(stamp)] training (6 h; log results/twoclub_m1_train.log) =="
$PY -u -m experiments.train_rl --config configs/rl_2club.json >> results/twoclub_m1_train.log 2>&1 || fail "training"
tail -3 results/twoclub_m1_train.log

echo "== [$(stamp)] evaluation (log results/twoclub_m1_evaluation.log) =="
$PY -u -m experiments.eval_2club >> results/twoclub_m1_evaluation.log 2>&1 || fail "evaluation"
tail -40 results/twoclub_m1_evaluation.log

push_results
echo "ALL DONE [$(stamp)]"
