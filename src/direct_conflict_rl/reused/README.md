# Reused code

Copied on 2026-11-15 from `../ghcevs_improvement/src/` (decision N12). Only the
import paths were changed. These files were tested in the old project; their
interpretation choices are the old decisions D1-D21.

| File | Source | Used for |
|---|---|---|
| `core.py` | `src/core.py` | adjacency-dict helpers for GHCEVS |
| `heuristics/ghcevs.py` | `src/heuristics/ghcevs.py` | GHCEVS baseline (D1-D12) |
| `exact/ilp.py` | `src/exact/ilp.py` | `cevs_cost` (the cost of a cluster family, D18) |
| `exact/cover_ilp.py` | `src/exact/cover_ilp.py` | exact optimum on small graphs (D20) |
| `generators/` | `src/generators/` | planted, ER, BA, WS graphs |

Not copied: the old RL environment, network, checkpoints and results.

Added on 2026-11-27 for the split-only and 2-club plug-ins (N18), import paths only changed:

| File | Source | Used for |
|---|---|---|
| `heuristics/clique_cover.py` | `src/heuristics/clique_cover.py` | greedy clique cover (split-only baseline, budget rule) |
| `heuristics/twoclub.py` | `src/heuristics/twoclub.py` | 2CCEDVS (2-club baseline, old D29-D34) |
| `exact/clique_ilp.py` | adapted from `src/cluster_vertex_splitting.py` (`exact`) | split-only optimum (time limit, clique cap added) |
