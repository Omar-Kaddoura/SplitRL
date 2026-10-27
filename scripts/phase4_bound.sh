#!/usr/bin/env bash
# Phase 4, item 1 (DECISIONS.md D63): proven lower bounds on the dense M3 graphs, runs unattended (about 11 h):
#   tests -> GATE: the 3 dense graphs where the old bound gave 0 (about 20 min) -> smoke -> all 151 M3 graphs
#   -> commit + push the results (also if a stage fails, with the logs).
# Resumable: run it again and finished graphs are skipped.
# Start:  nohup bash scripts/phase4_bound.sh > results/phase4_bound_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
stamp() { date +%H:%M; }

# Git in WSL may have no identity set; fall back to the one of the earlier result commits.
GITID=()
git config user.name >/dev/null || GITID=(-c user.name="Omar Kaddoura" -c user.email=omaryassir@gmail.com)

push_results() {
  git add results/dense_check_d63.csv results/dense_bound.csv 2>/dev/null; git add -f results/phase4_bound*.log 2>/dev/null
  git "${GITID[@]}" commit -q -m "Phase 4: dense lower-bound results (D63)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase || true; git push -q && echo "[$(stamp)] results pushed" || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] tests (bound never above the optimum, tight on sparse presets) =="
$PY -m tests.test_lower_bounds || fail "lower-bound tests"

echo "== [$(stamp)] GATE: planted dense n=40, seeds 0-2 (old bound: 0, best known 86/88/79) =="
$PY -u -m experiments.dense_headroom --sources synthetic --families planted_dense --sizes 40 --seeds 0 1 2 \
  --exact-time 0 --ls-time 60 --ls-seeds 1 --lb-time 900 --workers 3 --out results/dense_check_d63.csv \
  >> results/phase4_bound_gate.log 2>&1 || fail "gate run"
tail -15 results/phase4_bound_gate.log
$PY - <<'EOF' || fail "GATE NOT PASSED: the bound is still weak on dense graphs (see results/dense_check_d63.csv)"
import csv, sys
rows = [r for r in csv.DictReader(open("results/dense_check_d63.csv")) if not r["error"]]
ok = [r for r in rows if r["lb"] and int(r["lb"]) >= 0.95 * int(r["best_known"])]
for r in rows:
    print(f"seed {r['seed']}: best known {r['best_known']}, proven {r['lb']}, converged {r['lb_converged']}, LP {r['lp_value']}")
print(f"gate: {len(ok)}/{len(rows)} graphs with bound >= 95% of best known (need 2)")
sys.exit(0 if len(ok) >= 2 else 1)
EOF
echo "GATE PASSED"

echo "== [$(stamp)] smoke =="
$PY -u -m experiments.dense_bound --limit 2 --lb-time 60 --ls-time 5 --workers 2 --out results/dense_bound_smoke.csv \
  || fail "smoke"
rm -f results/dense_bound_smoke.csv

echo "== [$(stamp)] all M3 graphs (about 10 h; log results/phase4_bound_main.log) =="
$PY -u -m experiments.dense_bound --workers 4 >> results/phase4_bound_main.log 2>&1 || fail "main run"
tail -25 results/phase4_bound_main.log

push_results
echo "ALL DONE [$(stamp)]"
