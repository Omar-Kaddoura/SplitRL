#!/usr/bin/env bash
# N22 (DECISIONS.md): SplitRL on real-world graphs, as it is (trained only on synthetic graphs). About 1-1.5 h.
#   PACE 2021 cluster-editing instances with 20-120 vertices (55 graphs, built from real data) + 4 classic
#   social networks (networkx), for CEVS, 2-club and split-only IN PARALLEL: exact method (60 s), the
#   problem's heuristic, the in-game greedy, SplitRL and SplitRL best of 1 + 4 sampled runs.
#   -> results/real_<TAG>.md -> commit + push.
# Can run next to scripts/n21.sh (small GPU use; each exact step uses 2 worker processes).
# Networks (override with env vars): CEVS, TWOCLUB, SPLITONLY; TAG names the outputs. Defaults: the N20 networks.
#   After N21:  TAG=n21 CEVS=checkpoints/n21_cevs/best.pt TWOCLUB=checkpoints/n21_twoclub/best.pt bash scripts/real.sh
# Start (from direct_conflict_rl/):  nohup bash scripts/real.sh > results/real_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
TAG=${TAG:-n20}
CEVS=${CEVS:-checkpoints/n20_cevs/best.pt}
TWOCLUB=${TWOCLUB:-checkpoints/n20_twoclub/best.pt}
SPLITONLY=${SPLITONLY:-checkpoints/n20_splitonly/best.pt}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "real graphs ($TAG)" $$ "results/real_${TAG}_*.log" &

push_results() {
  git add -f results/real_${TAG}* 2>/dev/null
  git commit -q -m "N22: SplitRL on real-world graphs ($TAG networks)" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] data + networks =="
if [ ! -f ../ghcevs_improvement/data/pace2021/pace-exact.csv ]; then
  (cd ../ghcevs_improvement && bash scripts/get_pace2021.sh) || fail "PACE 2021 download"
fi
ls ../ghcevs_improvement/data/pace2021/exact/*.gr | wc -l
for f in "$CEVS" "$TWOCLUB" "$SPLITONLY"; do [ -f "$f" ] || fail "$f missing"; done
$PY -c "import networkx as nx; print('networkx', nx.__version__); nx.les_miserables_graph()" || fail "networkx"

echo "== [$(stamp)] SplitRL on real graphs: cevs ($CEVS), twoclub ($TWOCLUB), splitonly ($SPLITONLY) =="
pids=()
for P in cevs twoclub splitonly; do
  case $P in cevs) CK=$CEVS;; twoclub) CK=$TWOCLUB;; splitonly) CK=$SPLITONLY;; esac
  $PY -u -m experiments.real_eval --problem $P --ckpt "$CK" --tag "$TAG" --workers 2 \
      > results/real_${TAG}_$P.log 2>&1 &
  pids+=($!)
done
bad=0
for pid in "${pids[@]}"; do wait "$pid" || bad=1; done
for P in cevs twoclub splitonly; do tail -3 results/real_${TAG}_$P.log; done
grep -h "INVALID" results/real_${TAG}_*.log && echo "WARNING: invalid episodes above (counted as missing)"

echo "== [$(stamp)] summary =="
$PY -m experiments.real_eval --summary --tag "$TAG" > /dev/null || fail "summary"
sed -n '1,40p' results/real_${TAG}.md

push_results
[ $bad -eq 0 ] || { echo "[$(stamp)] SOME RUNS FAILED (see above)"; exit 1; }
echo "ALL DONE [$(stamp)]"
