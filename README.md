# SplitRL: Deep Graph Reinforcement Learning for Overlapping Clustering by Vertex Splitting

Code, configurations, trained networks and result logs for the paper

> O. Kaddoura, *SplitRL: Deep Graph Reinforcement Learning for Overlapping Clustering by Vertex Splitting*
> (manuscript, target: IEEE Transactions on Neural Networks and Learning Systems). PDF and LaTeX source in [`paper/`](paper/).

SplitRL is one reinforcement-learning framework for three NP-hard vertex-splitting problems:
**Cluster Editing with Vertex Splitting (CEVS)**, **2-club clustering with vertex splitting** and
**Cluster Vertex Splitting (split-only)**. A graph neural network scores conflict-local edge additions,
deletions and vertex splits; a problem plug-in defines conflicts, legal operations and completion.

## Repository layout

| Path | Contents |
|---|---|
| `src/direct_conflict_rl/` | The method. `game.py`: shared game core (state, candidates, features, step, budget rule). `env.py`, `problems.py`: the three problem plug-ins, baselines and exact solvers. `model.py`, `dqn.py`: Q-network and double DQN. `api.py`: rollout-based policy improvement (real graphs). `policies.py`: greedy and random players. `verify.py`, `replay.py`: independent episode checkers. `reused/`: GHCEVS, 2CCEDVS, clique cover, exact ILPs, graph generators. |
| `experiments/` | Entry points (`python3 -m experiments.<name>`): `train.py` (DQN training + test), `real_eval.py`, `n24_*.py` (rollout data, training, selection, evaluation), `*_compare.py` (tables). |
| `configs/` | One JSON file per training/test run (graph distribution, sizes, minutes, starting network). |
| `scripts/` | One shell script per experiment, in the order they were run (see below). Each script starts with a comment saying what it does, how long it takes and what it needs. |
| `tests/` | Unit tests of the game, plug-ins, agent and rollout labels. |
| `checkpoints/` | Trained networks (`<run>/best.pt`), one per training stage. |
| `results/` | Every per-graph result (`*_test.csv`), summary (`*_summary.csv`), training curve (`*_curve.csv`), log (`*.log`) and table (`*.md`) used in the paper. |
| `docs/` | `METHODOLOGY.md` (game specification) and `DECISIONS.md` (dated research log; experiment ids M0-M3 and N15-N25 below refer to it). |
| `paper/` | The manuscript (PDF + LaTeX). |

## Setup

Requires Python 3.10+ and, for training, an NVIDIA GPU (CPU works, but slowly).

Tested with: Python 3.14.4, PyTorch 2.14.1 (CUDA 12.6), NumPy 2.5.3, SciPy 1.18.1, networkx 3.7 on Ubuntu 26.04.1 LTS (WSL2), GPU NVIDIA RTX A4500.

```bash
git clone https://github.com/Omar-Kaddoura/rl-vertex-splitting.git
cd rl-vertex-splitting
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # for CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu124
bash scripts/get_pace2021.sh             # PACE 2021 real graphs (pinned commit, ~13 MB) -> data/pace2021/
```

Check the installation (each takes seconds to a minute):

```bash
python3 -m tests.test_env        # game core
python3 -m tests.test_problems   # the three plug-ins, exact solvers, baselines
python3 -m tests.test_agent      # network + DQN
python3 -m tests.test_n24        # rollout labels (real-graph training)
```

All commands are run from the repository root. The scripts pin BLAS to one thread per process and run
several processes in parallel; the paper's runs used one workstation with an NVIDIA RTX A4500 (20 GB)
and a multi-core CPU under Ubuntu on WSL2.

## Option A: re-evaluate the trained networks (no training)

The networks of the paper are in `checkpoints/`. Each command below re-plays a test set with a shipped
network and writes new files next to the original ones, so the two can be compared directly.
Synthetic test graphs are regenerated from fixed seeds; the exact ILP runs with a time limit, so on a
slower or faster machine a few graphs can switch between "proven optimum" and "best known", and sampled
runs (best of 1 + k) can differ slightly.

**Synthetic graphs (Table "Synthetic overlapping-cluster graphs")**, e.g. CEVS at 30-60 vertices:

```bash
python3 -u -m experiments.train --config configs/n20_cevs.json --name check_n20_cevs \
        --test-only checkpoints/n20_cevs/best.pt
# compare results/check_n20_cevs_summary.csv with results/n20_cevs_summary.csv
```

| Table row | `--config` | `--test-only` |
|---|---|---|
| CEVS / 2-club / split-only, 30-60 | `configs/n20_<p>.json` | `checkpoints/n20_<p>/best.pt` |
| split-only, 61-120 | `configs/n20_splitonly_big.json` | `checkpoints/n20_splitonly/best.pt` |
| CEVS / 2-club, 61-120 | `configs/n21_<p>.json` | `checkpoints/n21_<p>/best.pt` |
| CEVS / 2-club, 121-200 | `configs/n21_<p>_big.json` | `checkpoints/n21_<p>/best.pt` |

(`<p>` is `cevs`, `twoclub` or `splitonly`.)

**Real graphs (Table "CEVS on 32 real-graph evaluation instances")**, under an hour on 14 cores:

```bash
python3 -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt --tag check --workers 14
# compare results/n24_check.md with results/n24.md   (--only quick skips the slow in-game greedy players)
```

**Five larger dense PACE graphs (Table "Five larger dense PACE graphs")**, about 7 h on 13 cores:

```bash
python3 -u -m experiments.n24_eval --set dense --tag dense_check --K 10 --K-greedy 10 --max-same 30 --workers 13
# compare results/n24_dense_check.md with results/n24_dense.md
```

## Option B: retrain everything from scratch

Training is a size curriculum (paper, Table "Training stages"): only the first network starts from random
weights; every later stage starts from the previous network. Run the scripts in this order; each one
checks that its starting network exists, runs the unit tests and a short smoke run first, can be
resumed by starting it again, and writes its logs and tables to `results/`.

```bash
nohup bash scripts/m0.sh  > results/m0_run.log  2>&1 &    # wait for each to finish before the next
```

| # | Script | Paper | What it does | Time (as run) |
|---|---|---|---|---|
| 1 | `scripts/m0.sh` | Sec. "Test-time sampling and verification" | Game checks without learning: best play vs exact optimum on tiny graphs; random / greedy / GHCEVS rollouts | ~1 h, CPU |
| 2 | `scripts/m1.sh` | Stage 1 (CEVS) | CEVS network from random weights, 10-15 vertices, 60 min | ~1 h |
| 3 | `scripts/n18.sh` | Stage 1 (2-club, split-only) | 2-club and split-only networks, from random weights and from the CEVS stage-1 network | ~4 h |
| 4 | `scripts/m2.sh` | Stage 2; Table "Size transfer", top | CEVS at 20-40 vertices: zero-shot, fresh (random weights) and warm start, 180 min each | ~7 h |
| 5 | `scripts/m3.sh` | Stage 3 | All three problems, 50-100 vertices, 75 min, in parallel | ~12 h |
| 6 | `scripts/n20.sh` | Stage 4; Table "Synthetic" (30-60, split-only 61-120); Fig. "Validation gap" | All three problems on overlapping clusters, 30-60 vertices, 240 min, in parallel | ~11 h |
| 7 | `scripts/n21.sh` | Stage 5; Table "Synthetic" (61-120, 121-200); Table "Size transfer", bottom | CEVS and 2-club at 60-120 vertices, 210 min | ~10 h |
| 8 | `TAG=n21 CEVS=checkpoints/n21_cevs/best.pt TWOCLUB=checkpoints/n21_twoclub/best.pt bash scripts/real.sh` | Sec. "Real graphs", zero-shot | Synthetic networks on the 59 real graphs, with the 60 s ILP references used by steps 9-11 | ~1.5 h |
| 9 | `scripts/n23.sh` | Sec. "Rollout-based policy improvement" (DQN fine-tuning fails) | CEVS DQN fine-tuning on the PACE train half | ~5 h |
| 10 | `scripts/n24.sh` | Algorithm 1; Table "Real graphs" | Rollout-based policy improvement (2 rounds) on the PACE train half, checkpoint choice on 6 validation graphs, one test on the 32 held-out graphs | ~4 h, CPU |
| 11 | `scripts/n25.sh` | Table "Five larger dense PACE graphs" | The N24 network and all baselines on 5 dense graphs with 121-160 vertices | ~7 h, CPU |

`scripts/n24_v2.sh` is the label variant reported as worse on validation (Sec. "Rollout-based policy
improvement"). `scripts/n24_night*.sh` are the exact overnight scripts of the N24 run, kept as a record;
`scripts/n24.sh` is the same pipeline in one file (see its header). `scripts/heartbeat.sh` only posts
progress snapshots to the git branch `progress` during unattended runs; the run scripts also commit and
push their results at the end, which simply fails harmlessly without push rights.

Each training stage was run once with one seed, as stated in the paper's limitations; data collection
and training are time-bounded, so a rerun gives networks of similar, not identical, quality.

## Where each result of the paper comes from

| Paper | Files in `results/` |
|---|---|
| Table "Synthetic overlapping-cluster graphs" | `n20_compare.md`, `n21_compare.md`; per graph: `n20_*_test.csv`, `n21_*_test.csv` |
| Table "Training stages" | `configs/m1*.json`, `m2.json`, `m3_*.json`, `n20_*.json`, `n21_*.json`; logs `m1*.log`, `m2_*.log`, `m3_*.log`, `n20_*.log`, `n21_*.log` |
| From-CEVS start (split-only 5.8% vs 58% after 5 min) | `m1_splitonly_fromcevs_curve.csv`, `m1_splitonly_curve.csv`, `n18_compare.md` |
| Fig. "Validation gap during training stage 4" | `n20_cevs_curve.csv`, `n20_twoclub_curve.csv`, `n20_splitonly_curve.csv` |
| Table "Size transfer and warm start" | `m2_compare.md` (top), `n21_compare.md` and `n20_*_big_summary.csv` (bottom) |
| Zero-shot on real graphs | `real_n21.md`, `real_n21_cevs.csv` |
| DQN fine-tuning on real graphs | `n23_cevs_pace.log`, `n23_cevs_pace_curve.csv` |
| Rollout data, selection, v2 variant | `n24_progress.log`, `n24_select_b1.log`, `n24_select_b2.log`, `n24_v2_run.log` |
| Table "Real graphs" | `n24.md`, `n24_test.csv` |
| Table "Five larger dense PACE graphs" | `n24_dense.md`, `n24_dense.csv`, `n24_dense_games.csv` |
| Verification before training | `m0_plugins.csv`, `m0_plugins.log`, `m0_completeness.csv` |

## Data and baselines

- **Synthetic graphs** are generated from fixed seeds (`src/direct_conflict_rl/reused/generators/`);
  training, validation and test seeds are disjoint.
- **Real graphs**: PACE 2021 Cluster Editing exact-track instances (downloaded by `scripts/get_pace2021.sh`
  from <https://github.com/PACE-challenge/Cluster-Editing-PACE-2021-instances>, not redistributed here)
  and four social networks shipped with networkx.
- **GHCEVS** and **2CCEDVS** are our reimplementations (no code was published for either),
  in `src/direct_conflict_rl/reused/heuristics/ghcevs.py` and `twoclub.py`; the greedy clique cover (split-only) is in `clique_cover.py`.
- **Exact solutions**: set-cover ILPs solved with HiGHS through SciPy (`src/direct_conflict_rl/reused/exact/`).

## Citation

```bibtex
@unpublished{kaddoura2026splitrl,
  author = {Omar Kaddoura},
  title  = {{SplitRL}: Deep Graph Reinforcement Learning for Overlapping Clustering by Vertex Splitting},
  note   = {Manuscript},
  year   = {2026},
  url    = {https://github.com/Omar-Kaddoura/rl-vertex-splitting}
}
```
