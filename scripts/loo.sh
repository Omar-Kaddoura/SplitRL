#!/usr/bin/env bash
# Leave-one-type-out (DECISIONS.md D65): 6 models, each the wide mix WITHOUT one graph type
# (ER, planted, BA, WS, LFR, PACE); the wide models pace_wide_s0-2 (all types) are the reference.
#   bash scripts/loo.sh smoke    tests + tiny training/eval of every arm (about 20 min), cleans up
#   bash scripts/loo.sh stage1   seed 0: train the 6 models (about 7 h), evaluate -> EXPLORATORY
#   bash scripts/loo.sh stage2   seeds 1, 2: train 12 models (about 15 h), evaluate seeds 0-2 -> main result
# Unattended: nohup bash scripts/loo.sh stage1 > results/loo_stage1_run.log 2>&1 &
# Resumable (finished runs and evaluated graphs are skipped). PARALLEL=3 trains 3 at a time (default 2;
# fair either way: every run gets the same 1.2 M game steps). Evaluation runs alone, after all
# training, because its budgets are wall-clock; the script refuses to start while eval_scale runs.
# Results are committed and pushed at the end (also if a stage fails, with the logs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
PARALLEL=${PARALLEL:-2}
TYPES="er planted ba ws lfr pace"
stamp() { date +%H:%M; }

# Live monitoring: status snapshot pushed to branch 'progress' every 15 min (scripts/heartbeat.sh)
[ -n "${NO_HEARTBEAT:-}" ] || bash scripts/heartbeat.sh "Leave-one-type-out (D65) ${1:-}" $$ 'results/loo_*run.log' 'results/loo_*_train.log' 'results/loo*evaluation.log' >/dev/null 2>&1 &

GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/loo_*_curve.csv results/loo_s0_eval.csv results/loo_s0_summary.csv results/loo_eval.csv results/loo_summary.csv 2>/dev/null
  git add -f results/loo_*.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Leave-one-type-out results, $1 (D65)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $2"; push_results "$1"; exit 1; }

pgrep -f "experiments.eval_scale" >/dev/null && { echo "eval_scale is still running; wait until it has finished (wall-clock budgets)"; exit 2; }

train_runs() {   # train_runs STAGE SEED... : all 6 left-out types for each seed, PARALLEL at a time
  local stage=$1; shift
  local jobs=() s t
  for s in "$@"; do for t in $TYPES; do jobs+=("$t $s"); done; done
  printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -L 1 bash -c '
    t=$0; s=$1; name=loo_${t}_s$s
    echo "[$(date +%H:%M)] start $name (log: results/${name}_train.log)"
    '"$PY"' -u -m experiments.train_rl --config configs/rl_loo_$t.json --seed $s --name $name \
      >> results/${name}_train.log 2>&1 || { echo "FAILED $name, see results/${name}_train.log"; exit 1; }
    echo "[$(date +%H:%M)] done  $name: $(tail -1 results/${name}_train.log)"' || fail "$stage" "training"
}

need_wide() {
  for s in "$@"; do
    ls checkpoints/pace_wide_s$s/best.pt >/dev/null 2>&1 || { echo "missing reference agent checkpoints/pace_wide_s$s"; exit 2; }
  done
}

case "${1:-}" in
  smoke)
    echo "== tests [$(stamp)] =="
    $PY -m tests.test_loo && $PY -m tests.test_pace_mix && $PY -m tests.test_rl_agent || { echo "TESTS FAILED"; exit 1; }
    echo "== tiny training of every arm, seed 99 [$(stamp)] =="
    for c in pace_wide $(for t in $TYPES; do echo loo_$t; done); do
      cfg=configs/rl_${c}.json; [ $c = pace_wide ] && cfg=configs/rl_pace_wide.json
      $PY -u -m experiments.train_rl --config $cfg --seed 99 --name ${c}_s99 \
        --steps 3200 --eval-every-steps 800 --warmup 500 --fresh > results/loo_smoke_train_$c.log 2>&1 \
        || { tail -20 results/loo_smoke_train_$c.log; echo "SMOKE FAILED (training $c)"; exit 1; }
    done
    echo "== tiny evaluation [$(stamp)] =="
    $PY -u -m experiments.eval_loo --seeds 99 --allow-unfinished --limit 2 --workers 2 --out loo_smoke \
      || { echo "SMOKE FAILED (evaluation)"; exit 1; }
    rm -rf checkpoints/pace_wide_s99 checkpoints/loo_*_s99
    rm -f results/pace_wide_s99_curve.csv results/loo_*_s99_curve.csv results/loo_smoke_* results/loo_smoke_train_*.log
    echo "SMOKE PASSED [$(stamp)]"
    ;;
  stage1)
    need_wide 0
    echo "== stage 1: train the 6 leave-one-out models, seed 0 [$(stamp)] =="
    train_runs stage1 0
    echo "== stage 1: evaluate seed 0 (EXPLORATORY) [$(stamp)] =="
    $PY -u -m experiments.eval_loo --seeds 0 --out loo_s0 >> results/loo_s0_evaluation.log 2>&1 || fail stage1 "evaluation"
    tail -40 results/loo_s0_evaluation.log
    push_results stage1
    echo "STAGE 1 DONE [$(stamp)]"
    ;;
  stage2)
    need_wide 0 1 2
    echo "== stage 2: train seeds 1 and 2 [$(stamp)] =="
    train_runs stage2 1 2
    echo "== stage 2: evaluate seeds 0, 1, 2 [$(stamp)] =="
    $PY -u -m experiments.eval_loo --seeds 0 1 2 --out loo >> results/loo_evaluation.log 2>&1 || fail stage2 "evaluation"
    tail -50 results/loo_evaluation.log
    push_results stage2
    echo "STAGE 2 DONE [$(stamp)]"
    ;;
  *)
    echo "usage: bash scripts/loo.sh smoke|stage1|stage2"; exit 2 ;;
esac
