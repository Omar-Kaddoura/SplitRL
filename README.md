# RL for Cluster Editing with Vertex Splitting (CEVS)

Research code: does a reinforcement-learning policy improve vertex-splitting
heuristics for CEVS? Plan and problem definition: `CLAUDE.md`.
Every interpretation choice: `DECISIONS.md`.

## Setup

```bash
python3 -m pip install -r requirements.txt
bash scripts/build_lfr.sh        # fetch + build the overlapping LFR generator (needs git, g++, make)
```

## Tests

```bash
python3 -m tests.test_ghcevs
python3 -m tests.test_generators
python3 -m tests.test_exact
```

## Layout

| Path | What |
|---|---|
| `src/core.py` | graph utilities, op replay, legality check |
| `src/heuristics/ghcevs.py` | GHCEVS baseline (Abu-Khzam et al. 2021) |
| `src/generators/` | planted overlapping clusters, ER / BA / WS, LFR |
| `src/exact/` | exact CEVS: cluster-cover ILP (main), slot ILP, brute force |
| `configs/` | generator presets |
| `experiments/` | experiment scripts; results go to `results/*.csv` |
| `src/cluster_vertex_splitting.py` | planning-phase code (split-only variant) |

## Experiments

```bash
python3 -m experiments.generator_summary      # graph stats + GHCEVS
python3 -m experiments.validate_exact         # exact solvers vs brute force (tiny graphs)
python3 -m experiments.exact_scaling 20 40 60 # exact vs GHCEVS
```

Long experiments run at low CPU priority with few workers and append results
row by row, so they can be stopped and resumed.
