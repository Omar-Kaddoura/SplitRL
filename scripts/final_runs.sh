#!/usr/bin/env bash
# Final experiment list (DECISIONS.md D67), runs unattended, one stage after the other (about 2.5 days):
#   tests -> 1. PACE reserve exact051-056 (about 1 h)
#         -> 2. 2-club and split-only, training seeds 1 and 2 (360 min each, alone on the GPU) + evaluation
#         -> 3. leave-one-type-out (D65): smoke -> stage1 -> stage2
# Results are committed and pushed after every stage (also if a stage fails, with the logs).
# Resumable: run it again; finished stages, trainings and evaluated graphs are skipped.
# Start:  nohup bash scripts/final_runs.sh > results/final_runs.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

# Live monitoring: status snapshot pushed to branch 'progress' every 15 min (scripts/heartbeat.sh)
bash scripts/heartbeat.sh "Final runs (D67)" $$ 'results/final_runs.log' 'results/final_reserve.log' \
  'results/*_s[12]_train.log' 'results/*_s[12]_evaluation.log' 'results/loo_*run.log' 'results/loo*evaluation.log' >/dev/null 2>&1 &

GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/speed_reserve*.csv results/twoclub_m1_s* results/splitonly_m1_s* 2>/dev/null
  git add -f results/final_*.log results/*_s[12]_train.log results/*_s[12]_evaluation.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Final runs: $1 (D67)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results "failed at $1"; exit 1; }

pgrep -f "python3 .*-m experiments" >/dev/null && { echo "other experiments are running; wait until they have finished (wall-clock budgets)"; exit 2; }
for s in 0 1 2; do
  ls checkpoints/pace_wide_s$s/best.pt >/dev/null 2>&1 || fail "no trained agent checkpoints/pace_wide_s$s"
done
for r in twoclub_m1 splitonly_m1; do
  ls checkpoints/$r/best.pt >/dev/null 2>&1 || fail "no seed-0 agent checkpoints/$r"
done

echo "== [$(stamp)] tests =="
$PY -m tests.test_env && $PY -m tests.test_rl_agent && $PY -m tests.test_twoclub_env \
  && $PY -m tests.test_splitonly_env && $PY -m tests.test_loo || fail "tests"

echo "== [$(stamp)] 1. PACE reserve exact051-056 (log results/final_reserve.log) =="
$PY -u -m experiments.eval_speed --part reserve >> results/final_reserve.log 2>&1 || fail "PACE reserve"
tail -25 results/final_reserve.log
push_results "PACE reserve"

# 2. Seeds 1 and 2 for 2-club and split-only: same config and 360-minute budget as seed 0, one at a time.
seed_run() {   # seed_run CONFIG EVAL_MODULE BASENAME SEED
  local cfg=$1 ev=$2 name=$3_s$4
  if ! grep -q "^\[.*\] done:" results/${name}_train.log 2>/dev/null; then
    echo "[$(stamp)] training $name (log results/${name}_train.log)"
    $PY -u -m experiments.train_rl --config $cfg --seed $4 --name $name --fresh \
      >> results/${name}_train.log 2>&1 || fail "training $name"
    tail -1 results/${name}_train.log
  fi
  echo "[$(stamp)] evaluating $name (log results/${name}_evaluation.log)"
  $PY -u -m experiments.$ev --name $name >> results/${name}_evaluation.log 2>&1 || fail "evaluation $name"
  tail -30 results/${name}_evaluation.log
}
echo "== [$(stamp)] 2. 2-club and split-only, seeds 1 and 2 =="
for s in 1 2; do
  seed_run configs/rl_2club.json eval_2club twoclub_m1 $s
  seed_run configs/rl_splitonly.json eval_splitonly splitonly_m1 $s
  push_results "2-club + split-only seed $s"
done

echo "== [$(stamp)] 3. leave-one-type-out (D65; logs results/loo_*) =="
NO_HEARTBEAT=1 bash scripts/loo.sh smoke > results/loo_smoke_run.log 2>&1 || { tail -20 results/loo_smoke_run.log; fail "LOO smoke"; }
NO_HEARTBEAT=1 bash scripts/loo.sh stage1 > results/loo_stage1_run.log 2>&1 || fail "LOO stage1"
NO_HEARTBEAT=1 bash scripts/loo.sh stage2 > results/loo_stage2_run.log 2>&1 || fail "LOO stage2"
push_results "all stages"
echo "ALL DONE [$(stamp)]"
