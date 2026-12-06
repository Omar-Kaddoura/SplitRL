#!/usr/bin/env bash
# N25 (DECISIONS.md): is SplitRL useful where the greedy breaks down? 5 big dense real graphs (experiments/pace.py
# DENSE: 121-160 vertices, 30-72% of pairs are edges; all bigger than any training graph), CEVS, every game on one
# core: GHCEVS, in-game greedy (1 run and best of 10), base greedy (add penalty), SplitRL N24 (1 run, best of 10).
# Start (from direct_conflict_rl/):  nohup bash scripts/n25.sh > results/n25_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stamp() { date +%H:%M; }
push_results() {
  git add -f results/n24_dense.* results/n25_* 2>/dev/null
  git commit -q -m "N25: SplitRL N24 against the greedy on 5 big dense real graphs" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }
bash scripts/heartbeat.sh "N25 big dense graphs" $$ 'results/n25_*.log' &

echo "== [$(stamp)] check =="
[ -f checkpoints/n24_api/best.pt ] || fail "checkpoints/n24_api/best.pt missing (N24 network)"
cat checkpoints/n24_api/best.json; echo
$PY -m tests.test_n24 > /dev/null || fail "N24 tests"

echo "== [$(stamp)] smoke: 1 graph, 1 game per player =="
$PY -u -m experiments.n24_eval --set dense --tag dense_smoke --limit 1 --K 1 --K-greedy 1 --max-same 1 --workers 3 \
    > results/n25_smoke.log 2>&1 || fail "smoke (see results/n25_smoke.log)"
grep "exact059" results/n25_smoke.log | tail -1
rm -f results/n24_dense_smoke.*
echo "SMOKE PASSED"

echo "== [$(stamp)] 5 big dense graphs (log results/n25_eval.log) =="
$PY -u -m experiments.n24_eval --set dense --K 10 --K-greedy 10 --max-same 30 --workers 13 \
    --title "N25: SplitRL N24 against the greedy on 5 big dense real graphs (121-160 vertices, never trained at this size)" \
    > results/n25_eval.log 2>&1 || fail "eval (see results/n25_eval.log)"
grep -E "exact0" results/n25_eval.log | sed -E 's/^\[[0-9:]+\] //'

push_results
echo "ALL DONE [$(stamp)]"
