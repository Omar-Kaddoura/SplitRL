# Running the large-graph scaling test on the server

Question it answers: on 200-2,000-node graphs, does local search stay close to
optimal, and where does the exact ILP stop finishing? This decides whether RL
has room to help (see DECISIONS.md D26).

This test uses **CPU only**; the GPU is not needed yet.

## 0. Windows: use WSL (recommended)

WSL runs Ubuntu Linux inside Windows; after it is installed, every command in
this guide works unchanged (and it is the easiest route to the GPU for RL later).

1. Open **PowerShell as Administrator** and run: `wsl --install -d Ubuntu`
2. Restart the PC. Ubuntu opens and asks for a new username and password.
3. In the Ubuntu window, install the basics:
   ```bash
   sudo apt update && sudo apt install -y python3 python3-pip python3-venv git g++ make
   ```
4. Continue with step 1 below **inside the Ubuntu window**. Keep the project in
   the Linux home folder (`cd ~`), not under `/mnt/c/...` (much faster).
5. WSL stops when all Ubuntu windows are closed and idle. For the long run,
   keep one Ubuntu window open (minimised is fine) and stop Windows from
   sleeping (Settings > System > Power > Sleep: Never, while it runs).

Newer Ubuntu may refuse `pip install` system-wide; then use a virtual env:
`python3 -m venv .venv && source .venv/bin/activate` (and use `python` after that).

Without WSL (native Windows): use `python` instead of `python3`, skip
`build_lfr.sh` (it needs a C++ compiler) and add `--families ba ws er planted`
to the run command; start it with `start /B python -u -m experiments.large_scaling ...`.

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


---

# Dense headroom test (Phase 1): does RL have room?

Question: on dense graphs, how far is local search from a **proven lower
bound**? Details in DECISIONS.md D35-D39. CPU only.

**Memory:** a dense n = 100 graph can need several GB (the first run reached
7 GB per worker before the fixes in D39). Use `--workers 2` on a 16 GB machine,
and `--workers 1` if `free -g` shows less than about 8 GB available.

```bash
git pull
bash scripts/get_pace2021.sh            # downloads the PACE 2021 graphs (13 MB)
python3 -m tests.test_twoclub && python3 -m tests.test_lower_bounds
```

**Check the bound first** (3 dense graphs where the old bound was stuck near
0; about 15-60 min):

```bash
python3 -u -m experiments.dense_headroom --sources synthetic --families planted_dense \
  --sizes 40 --seeds 0 1 2 --workers 2 --out results/dense_check.csv
```

The "lower bound" lines should now climb towards the best-known value
(earlier: 79/86/88 best known vs proven 0/0/17).

**Full run** (83 graphs; worst case about 26 min per graph, so up to about
18 h with 2 workers; usually much less):

```bash
nohup python3 -u -m experiments.dense_headroom --workers 2 > results/dense_headroom.log 2>&1 &
tail -f results/dense_headroom.log                       # watch live (Ctrl-C stops watching, not the run)
python3 -m experiments.dense_headroom --summary-only      # table at any time
```

The log shows a timestamped line for every step of every graph (GHCEVS, each
local-search run, the exact attempt, the lower bound every 30 s with its
current value), a "DONE i/N" line with the result, peak memory and an estimate
of the time left after each graph, and a heartbeat line every minute.

A run resumes after a stop (run the same command again; finished graphs are
skipped). If the bound or solver code changed since rows were written, move
the old CSV away first so every graph is recomputed. When done, push only
`results/dense_headroom.csv`.

---

# Phase 2, checkpoint M1: does the RL agent learn at all?

Needs PyTorch with GPU support (once):

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The second line should print `True NVIDIA RTX A4500`. If it prints False, the
Windows NVIDIA driver may need updating for WSL; training still works on the
CPU, only slower.

Tests:

```bash
python3 -m tests.test_rl_agent && python3 -m tests.test_env
```

Training (30 minutes, live progress in the log, resumable):

```bash
nohup python3 -u -m experiments.train_m1 --fresh > results/m1.log 2>&1 &
tail -f results/m1.log
```

Every 3 minutes the log shows the learned player on 60 fixed tiny graphs
(gap to the optimum, % solved optimally, steps until the optimum is
reached); random and greedy are printed at the start. The last line says
"M1 PASSED" or "M1 NOT PASSED". Push `results/m1_curve.csv`,
`results/m1_summary.csv` and `results/m1.log`.

---

# Phase 2, checkpoint M2 (go/no-go): RL vs unguided search on dense graphs

```bash
git pull
python3 -m tests.test_rl_m2 && python3 -m tests.test_rl_agent
```

**Smoke test first** (about 10 min; separate name so the real run is untouched):

```bash
python3 -u -m experiments.train_rl --minutes 4 --eval-every 1 --name m2_smoke --fresh
python3 -u -m experiments.eval_m2 --name m2_smoke --limit 3
```

**Training** (3 hours, live progress, resumable, saves 10 snapshots + best.pt):

```bash
nohup python3 -u -m experiments.train_rl --config configs/rl_m2.json --fresh > results/m2_train.log 2>&1 &
tail -f results/m2_train.log
```

Every 10 minutes a line says how much better or worse than greedy the agent is
on 40 fixed validation graphs (wins / ties / losses).

**Evaluation** (after training; about 1-2 hours, resumable):

```bash
nohup python3 -u -m experiments.eval_m2 > results/m2_eval.log 2>&1 &
tail -f results/m2_eval.log
python3 -m experiments.eval_m2 --summary-only      # table at any time
```

Push `results/m2_curve.csv`, `results/m2_train.log`, `results/m2_eval.csv`,
`results/m2_eval.log`. Do not push `checkpoints/` (large; kept on the PC).

# Phase 2, after M2: fairness check (is the ensemble win learning or variety?)

Needs the M2 checkpoints (`checkpoints/m2/`, already on the PC). About 30-60 min, resumable.

```bash
git pull
python3 -m tests.test_env && python3 -m tests.test_rl_m2
python3 -u -m experiments.eval_fair --limit 2          # smoke test, about 1 min
rm results/m2_fair.csv                                  # drop the smoke rows
nohup python3 -u -m experiments.eval_fair > results/m2_fair.log 2>&1 &
tail -f results/m2_fair.log
python3 -m experiments.eval_fair --summary-only         # table at any time
```

Push `results/m2_fair.csv` and `results/m2_fair.log` only.

# Phase 2, Step 2: Version B (agent picks vertex AND move type)

About 3 h training + 1-1.5 h evaluation, resumable. Same graphs as M2.

```bash
git pull
python3 -m tests.test_version_b && python3 -m tests.test_rl_agent && python3 -m tests.test_env && python3 -m tests.test_rl_m2
# smoke test (about 15 min, separate name). It only checks that learning runs:
# from the 2nd check on, the log must show "loss <number>" (not "warm-up"), and the step
# count must keep growing between checks. The learned player will still be bad after 8 min.
python3 -u -m experiments.train_rl --config configs/rl_m2b.json --minutes 8 --eval-every 2 --warmup 1000 --name m2b_smoke --fresh
python3 -u -m experiments.eval_m2 --config configs/rl_m2b.json --name m2b_smoke --limit 3
# real run: training then evaluation, one log
nohup bash -c "python3 -u -m experiments.train_rl --config configs/rl_m2b.json --fresh && python3 -u -m experiments.eval_m2 --config configs/rl_m2b.json" > results/m2b.log 2>&1 &
tail -f results/m2b.log
# when done: Version A vs B on the same graphs
python3 -m experiments.compare_runs m2 m2b
```

If training stops early, resume without `--fresh`. Push `results/m2b_curve.csv`,
`results/m2b_eval.csv`, `results/m2b.log` (use `git add -f` for the log). Never push `checkpoints/`.

# Phase 2, after Version B: overnight run (bigger graphs + longer B training)

About 8-11 hours in total; resumable (if it stops, start the same command again).

```bash
git pull
python3 -m tests.test_version_b && python3 -m tests.test_rl_m2
python3 -u -m experiments.eval_large --out large_smoke --limit 1     # smoke, a few minutes
rm results/large_smoke_eval.csv
nohup bash scripts/overnight_m2b.sh > results/overnight_m2b.log 2>&1 &
tail -f results/overnight_m2b.log
python3 -m experiments.eval_large --summary-only      # bigger-graph table at any time
```

Push `results/large_eval.csv`, `results/m2b_long_curve.csv`, `results/m2b_long_eval.csv`
and `results/overnight_m2b.log` (`git add -f` for the log). Never push `checkpoints/`.

# Phase 2, M3: bigger and unseen graphs at equal time

Uses the trained agents `checkpoints/m2` and `checkpoints/m2b_long` (on the PC). About 7-8 h, resumable.

```bash
git pull
python3 -m tests.test_m3 && python3 -m tests.test_version_b
python3 -u -m experiments.eval_m3 --out m3_smoke --limit 2      # smoke, about 5 min
rm results/m3_smoke_eval.csv
nohup python3 -u -m experiments.eval_m3 > results/m3_eval.log 2>&1 &
tail -f results/m3_eval.log
python3 -m experiments.eval_m3 --summary-only                   # tables at any time
```

Push `results/m3_eval.csv` and `results/m3_eval.log` (`git add -f` for the log). Never push `checkpoints/`.

# PACE follow-up: original vs wider training mix (D52)

Question: does training on a wider mix (BA, WS, LFR and 12 PACE training graphs)
fix Version A's weakness on the real PACE graphs? Branch `codex/pace-wider-training`.
The 31 PACE test graphs (exact017-047) are never used for training or validation.

**Prerequisites (on the PC, once):** PyTorch with CUDA (Phase 2 M1 section),
the LFR build (`bash scripts/build_lfr.sh`), the PACE data
(`bash scripts/get_pace2021.sh`), and the M2 agent in `checkpoints/m2/`
(reference only; without it add `--no-ref` to the `eval_pace` lines in
`scripts/pace_mix.sh`). No other checkpoints are needed: both arms are trained
from scratch.

```bash
cd ~/rl-vertex-splitting
git fetch && git switch codex/pace-wider-training && git pull
bash scripts/get_pace2021.sh
```

**1. Smoke test** (about 15-20 min; tests, split/leakage check, tiny training
and evaluation; deletes its own files). The last line must be `SMOKE PASSED`,
and the preflight must print `PREFLIGHT PASSED`.

```bash
bash scripts/pace_mix.sh smoke 2>&1 | tee /tmp/pace_smoke.txt
```

**2. Stage 1 = seed 0, EXPLORATORY** (estimate: 3-4 h training with both arms
side by side, then about 3 h evaluation; the evaluation must run alone, so do
not use the PC for other heavy work).

```bash
nohup bash scripts/pace_mix.sh stage1 > results/pace_mix_stage1.log 2>&1 &
tail -f results/pace_mix_stage1.log                  # overview (Ctrl-C stops watching only)
tail -f results/pace_wide_s0_train.log               # one training run in detail
python3 -m experiments.eval_pace --out pace_mix_s0 --summary-only   # table at any time
```

**3. Stage 2 = seeds 1 and 2, main result** (estimate: 7-8 h training, then
about 5 h evaluation of all six agents; run it after stage 1, e.g. overnight).

```bash
nohup bash scripts/pace_mix.sh stage2 > results/pace_mix_stage2.log 2>&1 &
python3 -m experiments.eval_pace --out pace_mix --summary-only
```

Stop: `pkill -f scripts/pace_mix.sh; pkill -f experiments.train_rl; pkill -f experiments.eval_pace`.
Resume: run the same stage command again (finished runs and graphs are skipped).
`PARALLEL=1 bash scripts/pace_mix.sh stage1` trains one run at a time (slower,
equally fair: every run gets the same number of game steps).

**4. Push the results** (CSV only; no logs, no checkpoints, no data):

```bash
git add results/pace_orig_s0_curve.csv results/pace_wide_s0_curve.csv \
        results/pace_mix_s0_eval.csv results/pace_mix_s0_summary.csv          # after stage 1
git add results/pace_orig_s1_curve.csv results/pace_wide_s1_curve.csv \
        results/pace_orig_s2_curve.csv results/pace_wide_s2_curve.csv \
        results/pace_mix_eval.csv results/pace_mix_summary.csv                 # after stage 2
git diff --cached --stat
git commit -m "PACE follow-up results (stage N)" && git push
```


## Live monitoring (from 2026-10-28)
Every unattended run script starts `scripts/heartbeat.sh`: every 15 min it
force-pushes one file, `status.md` (stage, last log lines, CPU/RAM/GPU,
error lines), to the branch `progress`. It does not touch the working tree or
the results branch. Read it anywhere with
`git fetch -q origin progress && git show origin/progress:status.md`.
New run scripts must start it too (see scripts/phase4_scale2.sh).
