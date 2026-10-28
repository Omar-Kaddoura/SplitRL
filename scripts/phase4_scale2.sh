#!/usr/bin/env bash
# Scale test, take 2 (DECISIONS.md D66), runs unattended (about 11 h with 2 workers):
#   tests -> smoke (2 small graphs, both parts, a few minutes)
#   -> part B (500 nodes, one full game each, no clock)  -> part A (200/300 nodes, equal steps + equal time
#      with budgets from full games, ILP last) -> summary -> commit + push (also if a stage fails).
# Resumable: run it again and finished graphs are skipped.
# Start:  WORKERS=2 nohup bash scripts/phase4_scale2.sh > results/phase4_scale2_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

# Live monitoring: status snapshot pushed to branch 'progress' every 15 min (scripts/heartbeat.sh)
bash scripts/heartbeat.sh "Scale test take 2 (D66)" $$ 'results/phase4_scale2*.log' >/dev/null 2>&1 &

GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/scale2_eval.csv results/scale2_summary.csv 2>/dev/null; git add -f results/phase4_scale2*.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Scale test take 2: results (D66)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

pgrep -f "experiments.eval_scale " >/dev/null && fail "the old scale run is still running"
for s in 0 1 2; do
  ls checkpoints/pace_wide_s$s/best.pt >/dev/null 2>&1 || fail "no trained agent checkpoints/pace_wide_s$s"
done

echo "== [$(stamp)] tests =="
$PY -m tests.test_env && $PY -m tests.test_exact && $PY -m tests.test_rl_agent && $PY -m tests.test_twoclub_env \
  || fail "tests"

echo "== [$(stamp)] smoke =="
$PY -u -m experiments.eval_scale2 --smoke >> results/phase4_scale2_smoke.log 2>&1 || { tail -30 results/phase4_scale2_smoke.log; fail "smoke"; }
tail -3 results/phase4_scale2_smoke.log

echo "== [$(stamp)] part B: 500 nodes, equal steps (log results/phase4_scale2_main.log) =="
$PY -u -m experiments.eval_scale2 --part B >> results/phase4_scale2_main.log 2>&1 || { tail -30 results/phase4_scale2_main.log; fail "part B"; }
push_results

echo "== [$(stamp)] part A: 200/300 nodes, equal steps + equal time =="
$PY -u -m experiments.eval_scale2 --part A >> results/phase4_scale2_main.log 2>&1 || { tail -30 results/phase4_scale2_main.log; fail "part A"; }
$PY -u -m experiments.eval_scale2 --summary-only >> results/phase4_scale2_main.log 2>&1
tail -40 results/phase4_scale2_main.log

push_results
echo "ALL DONE [$(stamp)]"
