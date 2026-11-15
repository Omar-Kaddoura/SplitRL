#!/usr/bin/env bash
# Phase 4 scale test (DECISIONS.md D64), runs unattended (about 6-10 h, printed after the probe):
#   tests -> smoke (n=100, about 10 min) -> probe (step times + budgets on 200/500/1000 nodes)
#   -> 45 big graphs: GHCEVS, greedy team, 3 learned teams, local search, best-of-N, then the exact ILP
#   -> summary -> commit + push the results (also if a stage fails, with the logs).
# Resumable: run it again and finished graphs are skipped (the probe is kept if it exists).
# Start:  nohup bash scripts/phase4_scale.sh > results/phase4_scale_run.log 2>&1 &
# Fewer workers (less RAM):  WORKERS=2 nohup bash scripts/phase4_scale.sh > ... &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/scale_probe.csv results/scale_eval.csv results/scale_eval_summary.csv 2>/dev/null
  git add -f results/phase4_scale*.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Phase 4: scale test results on 200-1000 node graphs (D64)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

for s in 0 1 2; do
  ls checkpoints/pace_wide_s$s/best.pt >/dev/null 2>&1 || fail "no trained agent checkpoints/pace_wide_s$s (D52 runs)"
done

echo "== [$(stamp)] tests =="
$PY -m tests.test_scale && $PY -m tests.test_env && $PY -m tests.test_rl_agent || fail "tests"

echo "== [$(stamp)] smoke (n=100, short budgets) =="
$PY -u -m experiments.eval_scale --smoke >> results/phase4_scale_smoke.log 2>&1 || { tail -30 results/phase4_scale_smoke.log; fail "smoke"; }
tail -5 results/phase4_scale_smoke.log

if [ ! -s results/scale_probe.csv ]; then
  echo "== [$(stamp)] probe: step times and budgets (up to 40 min) =="
  $PY -u -m experiments.eval_scale --probe >> results/phase4_scale_probe.log 2>&1 || { tail -30 results/phase4_scale_probe.log; fail "probe"; }
fi
tail -20 results/phase4_scale_probe.log

echo "== [$(stamp)] main run (log results/phase4_scale_main.log) =="
$PY -u -m experiments.eval_scale >> results/phase4_scale_main.log 2>&1 || { tail -30 results/phase4_scale_main.log; fail "main run"; }
tail -45 results/phase4_scale_main.log

push_results
echo "ALL DONE [$(stamp)]"
