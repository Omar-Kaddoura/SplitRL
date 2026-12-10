#!/usr/bin/env bash
# N23 (DECISIONS.md): fine-tune SplitRL (CEVS) on the TRAIN half of the real PACE graphs, test on the held-out half.
#   check -> tests -> smoke runs -> train 240 min from the N21 CEVS network (GPU)
#   -> play the held-out half + 4 social networks (real_eval --split test, best of 1 + 4)
#   -> compare with the N21 network on the same graphs (n23_compare) -> commit + push.   About 7 h.
# Can run next to the 2-club real-data run. Resumable: run it again; training continues from last.pt.
# Start (from the repository root):  nohup bash scripts/n23.sh > results/n23_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stamp() { date +%H:%M; }

bash scripts/heartbeat.sh "N23 fine-tune on real graphs" $$ 'results/n23_*.log' 'results/n23_*_curve.csv' 'results/real_n23_*.log' &

push_results() {
  git add -f results/n23_* results/real_n23_* 2>/dev/null
  git commit -q -m "N23: SplitRL (CEVS) fine-tuned on half of the real PACE graphs, tested on the other half" \
       -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    && { git pull -q --rebase --autostash || true; git push -q && echo "[$(stamp)] results pushed" \
         || echo "[$(stamp)] PUSH FAILED (results are committed locally)"; } \
    || echo "[$(stamp)] nothing new to commit"
}
fail() { echo "[$(stamp)] FAILED at: $1"; push_results; exit 1; }

echo "== [$(stamp)] check + tests =="
[ -f checkpoints/n21_cevs/best.pt ] || fail "checkpoints/n21_cevs/best.pt missing (start network)"
[ -f results/real_n21_cevs.csv ] || fail "results/real_n21_cevs.csv missing (N21 network on real graphs)"
[ -f data/pace2021/pace-exact.csv ] || bash scripts/get_pace2021.sh || fail "PACE 2021 download"
$PY -c "from experiments.pace import pace_graphs as p; print('PACE train', len(p(20,120,'train')), 'test', len(p(20,120,'test')))" || fail "PACE split"
$PY -m tests.test_env || fail "game tests"
$PY -m tests.test_problems || fail "plug-in tests"
$PY -m tests.test_agent || fail "agent tests"

echo "== [$(stamp)] smoke runs =="
$PY -u -m experiments.train --config configs/n23_cevs_pace.json --name n23_smoke --minutes 1 --eval-every 0.5 \
    --warmup 200 --val 2 --exact-seconds 5 --fresh || fail "smoke training"
$PY -u -m experiments.real_eval --problem cevs --ckpt checkpoints/n23_smoke/best.pt --tag n23smoke --split test \
    --limit 2 --samples 1 --exact-seconds 5 --workers 1 || fail "smoke real_eval"
rm -rf checkpoints/n23_smoke results/n23_smoke_* results/real_n23smoke_*
echo "SMOKE PASSED"

echo "== [$(stamp)] fine-tune 240 min on the train half (log results/n23_cevs_pace.log) =="
$PY -u -m experiments.train --config configs/n23_cevs_pace.json >> results/n23_cevs_pace.log 2>&1 \
  || fail "training (see results/n23_cevs_pace.log)"
tail -4 results/n23_cevs_pace.log

echo "== [$(stamp)] held-out half + social networks (log results/real_n23_cevs.log) =="
$PY -u -m experiments.real_eval --problem cevs --ckpt checkpoints/n23_cevs_pace/best.pt --tag n23 --split test \
    --workers 2 > results/real_n23_cevs.log 2>&1 || fail "real_eval (see results/real_n23_cevs.log)"
$PY -m experiments.real_eval --summary --tag n23 > /dev/null || fail "summary"

echo "== [$(stamp)] comparison =="
$PY -m experiments.n23_compare > results/n23_compare.log 2>&1 || fail "comparison"
sed -n '1,40p' results/n23_compare.md

push_results
echo "ALL DONE [$(stamp)]"
