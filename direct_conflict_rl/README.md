# Direct RL for Cluster Editing with Vertex Splitting

Research question:

> Starting from the original graph, can reinforcement learning make better
> vertex-splitting and conflict-resolution decisions than hand-designed
> heuristics such as GHCEVS?

This project does **not** start from a clustering produced by GHCEVS. GHCEVS is
run separately as an end-to-end baseline on the same input graphs.

## Status (2026-11-27)

One RL framework for three vertex-splitting problems (N18): CEVS, split-only
clustering and 2-club clustering share the game core, network and training;
only a plug-in changes (`src/direct_conflict_rl/problems.py`). CEVS: M0, M1,
M2 passed (N15-N17; warm start from M1 is much better than fresh). New
plug-ins: run `nohup bash scripts/n18.sh > results/n18_run.log 2>&1 &` on the PC.

## Layout

| Path | Purpose |
|---|---|
| `METHODOLOGY.md` | Current research and game specification |
| `DECISIONS.md` | Decisions specific to this approach |
| `src/direct_conflict_rl/game.py` | Shared game core for every problem (state, candidates, features, step, budget rule) |
| `src/direct_conflict_rl/env.py`, `problems.py` | Problem plug-ins: CEVS; split-only and 2-club; registry, baselines, exact solvers |
| `src/direct_conflict_rl/verify.py` | Independent checker of finished episodes for every plug-in |
| `src/direct_conflict_rl/replay.py` | Independent checker of episodes + cost formula |
| `src/direct_conflict_rl/policies.py` | Random and greedy conflict players |
| `src/direct_conflict_rl/mdp_search.py` | Best possible play on tiny graphs |
| `src/direct_conflict_rl/model.py`, `dqn.py` | Q-network and DQN agent |
| `src/direct_conflict_rl/reused/` | GHCEVS, exact solver, generators copied from the old project |
| `tests/` | `python3 -m tests.test_env`, `tests.test_problems`, `tests.test_agent` |
| `experiments/`, `configs/`, `scripts/` | Runs per checkpoint: `scripts/m0.sh`, `m1.sh`, `m2.sh` (each starts with how to run it) |
| `results/` | CSV and log files of runs |

## Boundary with the previous project

Code may later be copied deliberately from `ghcevs_improvement` when it is
generic and verified, such as graph generators or exact evaluation tools.
The old RL environment, checkpoints, and result files are not part of this
methodology.
