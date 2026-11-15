# Direct RL for Cluster Editing with Vertex Splitting

Research question:

> Starting from the original graph, can reinforcement learning make better
> vertex-splitting and conflict-resolution decisions than hand-designed
> heuristics such as GHCEVS?

This project does **not** start from a clustering produced by GHCEVS. GHCEVS is
run separately as an end-to-end baseline on the same input graphs.

## Status (2026-11-15)

The plan was reviewed and revised (`DECISIONS.md` N5-N13). The game, an
independent replay checker, a random and a greedy player, and the checkpoint M0
experiments are written. Nothing has been run yet. Next: run M0 on the PC
(`scripts/m0.sh`), then build the network and training (M1).

## Layout

| Path | Purpose |
|---|---|
| `METHODOLOGY.md` | Current research and game specification |
| `DECISIONS.md` | Decisions specific to this approach |
| `src/direct_conflict_rl/env.py` | The game (state, candidates, step, budget rule) |
| `src/direct_conflict_rl/replay.py` | Independent checker of episodes + cost formula |
| `src/direct_conflict_rl/policies.py` | Random and greedy conflict players |
| `src/direct_conflict_rl/mdp_search.py` | Best possible play on tiny graphs |
| `src/direct_conflict_rl/reused/` | GHCEVS, exact solver, generators copied from the old project |
| `tests/` | `python3 -m tests.test_env` |
| `experiments/`, `configs/`, `scripts/` | M0 runs: `nohup bash scripts/m0.sh > results/m0_run.log 2>&1 &` |
| `results/` | CSV and log files of runs |

## Boundary with the previous project

Code may later be copied deliberately from `ghcevs_improvement` when it is
generic and verified, such as graph generators or exact evaluation tools.
The old RL environment, checkpoints, and result files are not part of this
methodology.
