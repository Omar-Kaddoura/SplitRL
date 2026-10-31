#!/usr/bin/env bash
# Final experiment list (DECISIONS.md D67), runs unattended overnight (about 12 h):
#   tests -> 1. PACE reserve exact051-056 (about 1 h; skipped once its summary exists)
#         -> 2. 2-club and split-only, training seeds 1 and 2: the 4 runs side by side, each with the
#               game-step count seed 0 reached in its 360 min (read from its training log), so sharing
#               the machine does not change the budget (about 7 h)
#         -> evaluation of the 4 runs, one at a time (wall-clock budgets; about 5 h)
# Results are committed and pushed after every stage (also if a stage fails, with the logs).
# Resumable: run it again; finished stages, trainings and evaluated graphs are skipped.
# Start:  nohup bash scripts/final_runs.sh > results/final_runs.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

# Live monitoring: status snapshot pushed to branch 'progress' every 15 min (scripts/heartbeat.sh)
bash scripts/heartbeat.sh "Final runs (D67)" $$ 'results/final_runs.log' 'results/final_reserve.log' \
  'results/*_s[12]_train.log' 'results/*_s[12]_evaluation.log' >/dev/null 2>&1 &

GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/speed_reserve*.csv results/twoclub_m1_s* results/splitonly_m1_s* 2>/dev/null
  git add -f results/final_*.log results/*_s[12]_train.log results/*_s[12]_evaluation.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Final runs: $1 (D67)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results "failed at $1"; exit 1; }

pgrep -f "python3 .*-m experiments" >/dev/null && { echo "other experiments are running; wait until they have finished (wall-clock budgets)"; exit 2; }
for s in 0 1 2; do
  ls checkpoints/pace_wide_s$s/best.pt >/dev/null 2>&1 || fail "no trained agent checkpoints/pace_wide_s$s"
done

seed0_steps() {   # game steps seed 0 reached, from the 'done: N steps' line of its training log
  sed -n 's/.*\] done: \([0-9]*\) steps.*/\1/p' results/$1_train.log 2>/dev/null | tail -1
}
TC_STEPS=$(seed0_steps twoclub_m1); SO_STEPS=$(seed0_steps splitonly_m1)
[ -n "$TC_STEPS" ] && [ -n "$SO_STEPS" ] || fail "no 'done: N steps' line in results/twoclub_m1_train.log or splitonly_m1_train.log"
echo "[$(stamp)] step budgets from seed 0: 2-club $TC_STEPS, split-only $SO_STEPS"

echo "== [$(stamp)] tests =="
$PY -m tests.test_env && $PY -m tests.test_rl_agent && $PY -m tests.test_twoclub_env \
  && $PY -m tests.test_splitonly_env || fail "tests"

if [ -f results/speed_reserve_summary.csv ]; then
  echo "== [$(stamp)] 1. PACE reserve: already done (results/speed_reserve_summary.csv) =="
else
  echo "== [$(stamp)] 1. PACE reserve exact051-056 (log results/final_reserve.log) =="
  $PY -u -m experiments.eval_speed --part reserve >> results/final_reserve.log 2>&1 || fail "PACE reserve"
  tail -25 results/final_reserve.log
  push_results "PACE reserve"
fi

# 2. Seeds 1 and 2: 4 trainings side by side (step budgets, checks every 1/18 of the budget,
#    about every 20 min as for seed 0), then the evaluations one at a time.
train() {   # train CONFIG NAME SEED STEPS
  echo "[$(stamp)] start $2 ($4 steps; log results/$2_train.log)"
  $PY -u -m experiments.train_rl --config $1 --seed $3 --name $2 --steps $4 --eval-every-steps $(( $4 / 18 )) \
    >> results/$2_train.log 2>&1 || { echo "[$(stamp)] FAILED $2, see results/$2_train.log"; return 1; }
  echo "[$(stamp)] done  $2: $(tail -1 results/$2_train.log)"
}
echo "== [$(stamp)] 2. training 2-club and split-only seeds 1 and 2, side by side =="
pids=()
for s in 1 2; do
  train configs/rl_2club.json twoclub_m1_s$s $s $TC_STEPS & pids+=($!)
  train configs/rl_splitonly.json splitonly_m1_s$s $s $SO_STEPS & pids+=($!)
done
ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail "training"

echo "== [$(stamp)] evaluation, one at a time =="
for s in 1 2; do
  for r in "twoclub_m1 eval_2club" "splitonly_m1 eval_splitonly"; do
    set -- $r; name=$1_s$s
    echo "[$(stamp)] evaluating $name (log results/${name}_evaluation.log)"
    $PY -u -m experiments.$2 --name $name >> results/${name}_evaluation.log 2>&1 || fail "evaluation $name"
    tail -30 results/${name}_evaluation.log
  done
  push_results "2-club + split-only seed $s"
done
echo "ALL DONE [$(stamp)]"
