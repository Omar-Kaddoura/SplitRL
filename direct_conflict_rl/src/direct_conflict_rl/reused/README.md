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
