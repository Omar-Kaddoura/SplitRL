# Running the large-graph scaling test on the server

Question it answers: on 200-2,000-node graphs, does local search stay close to
optimal, and where does the exact ILP stop finishing? This decides whether RL
has room to help (see DECISIONS.md D26).

This test uses **CPU only**; the GPU is not needed yet.

## 1. Setup (once)

```bash
git clone https://github.com/Omar-Kaddoura/rl-vertex-splitting
cd rl-vertex-splitting
python3 -m pip install -r requirements.txt
bash scripts/build_lfr.sh
python3 -m tests.test_ghcevs && python3 -m tests.test_generators && \
python3 -m tests.test_exact && python3 -m tests.test_baselines
```

## 2. Pick the number of workers

Each worker solves one graph at a time on one core, and the ILP on a
2,000-node graph can need a few GB of RAM. A safe choice:

    workers = min(number of CPU cores - 2, RAM in GB / 4)

Check with `nproc` and `free -g` (Linux).

## 3. Run (keeps going after you log out)

```bash
nohup python3 -u -m experiments.large_scaling --workers 8 > results/large_scaling.log 2>&1 &
tail -f results/large_scaling.log        # watch progress (Ctrl-C only stops watching)
```

Default run: 5 families x 4 sizes (200, 500, 1000, 2000) x 5 seeds = 100 graphs.
Per graph: GHCEVS, best-of-10 (<= 60 s), local search (60 s, with results at
1 s and 10 s too), exact ILP (<= 30 min).

**Expected time:** at most about 33 min per graph, so about 55 h / workers in
the worst case (about 7 h with 8 workers). Sparse families (WS, LFR) finish in
seconds, so the real time should be much lower.

Start small first if you like (about 10-20 min):

```bash
python3 -u -m experiments.large_scaling --sizes 200 500 --seeds 0 --workers 4
```

## 4. Stop / resume / summary

- Stop: `pkill -f experiments.large_scaling`
- Resume: run the same command again; finished graphs are skipped.
- Summary table at any time: `python3 -m experiments.large_scaling --summary-only`

## 5. Send the results back

```bash
git add results/large_scaling.csv
git commit -m "Large-graph scaling results"
git push
```
