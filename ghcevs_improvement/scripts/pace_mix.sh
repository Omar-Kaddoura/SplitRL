#!/usr/bin/env bash
# PACE follow-up (DECISIONS.md D52): original vs wider training mix.
#   bash scripts/pace_mix.sh smoke    tests + preflight + tiny training/eval (about 15 min), cleans up after itself
#   bash scripts/pace_mix.sh stage1   seed 0: train both arms, then evaluate  -> EXPLORATORY (single seed)
#   bash scripts/pace_mix.sh stage2   seeds 1, 2: train both arms, then evaluate all seeds 0-2 -> main result
# Resumable: if a stage stops, run the same command again (finished training runs and
# evaluated graphs are skipped). PARALLEL=1 trains one run at a time (default 2; fair
# either way, since every run gets the same number of game steps). Evaluation runs
# alone, after all training, because its time budgets are wall-clock.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
PARALLEL=${PARALLEL:-2}
stamp() { date +%H:%M; }

train_runs() {   # train_runs SEED... : both arms for each seed, PARALLEL at a time
  local jobs=() s arm
  for s in "$@"; do
    for arm in orig wide; do
      jobs+=("$arm $s")
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -L 1 bash -c '
    arm=$0; s=$1; name=pace_${arm}_s$s
    echo "[$(date +%H:%M)] start $name (log: results/${name}_train.log)"
    '"$PY"' -u -m experiments.train_rl --config configs/rl_pace_$arm.json --seed $s --name $name \
      >> results/${name}_train.log 2>&1 || { echo "FAILED $name, see results/${name}_train.log"; exit 1; }
    echo "[$(date +%H:%M)] done  $name: $(tail -1 results/${name}_train.log)"'
}

case "${1:-}" in
  smoke)
    echo "== tests [$(stamp)] =="
    $PY -m tests.test_pace_mix && $PY -m tests.test_m3 && $PY -m tests.test_rl_m2
    echo "== preflight [$(stamp)] =="
    $PY -m experiments.pace_preflight
    echo "== tiny training, seed 99 [$(stamp)] =="
    for arm in orig wide; do
      $PY -u -m experiments.train_rl --config configs/rl_pace_$arm.json --seed 99 --name pace_${arm}_s99 \
        --steps 3200 --eval-every-steps 800 --warmup 500 --fresh
    done
    echo "== tiny evaluation [$(stamp)] =="
    $PY -u -m experiments.eval_pace --seeds 99 --no-ref --allow-unfinished --limit 2 --out pace_smoke
    $PY -u -m experiments.eval_pace --seeds 99 --no-ref --allow-unfinished --limit 1 --part synthetic --out pace_smoke
    rm -rf checkpoints/pace_orig_s99 checkpoints/pace_wide_s99
    rm -f results/pace_orig_s99_curve.csv results/pace_wide_s99_curve.csv results/pace_smoke_eval.csv results/pace_smoke_summary.csv
    echo "SMOKE PASSED [$(stamp)]"
    ;;
  stage1)
    echo "== stage 1: train seed 0, both arms [$(stamp)] =="
    train_runs 0
    echo "== stage 1: evaluate seed 0 (EXPLORATORY) [$(stamp)] =="
    $PY -u -m experiments.eval_pace --seeds 0 --out pace_mix_s0
    echo "STAGE 1 DONE [$(stamp)]"
    ;;
  stage2)
    echo "== stage 2: train seeds 1 and 2, both arms [$(stamp)] =="
    train_runs 1 2
    echo "== stage 2: evaluate seeds 0, 1, 2 [$(stamp)] =="
    $PY -u -m experiments.eval_pace --seeds 0 1 2 --out pace_mix
    echo "STAGE 2 DONE [$(stamp)]"
    ;;
  *)
    echo "usage: bash scripts/pace_mix.sh smoke|stage1|stage2"; exit 2 ;;
esac
