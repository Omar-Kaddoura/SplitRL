# Direct RL for Cluster Editing with Vertex Splitting

Research question:

> Starting from the original graph, can reinforcement learning make better
> vertex-splitting and conflict-resolution decisions than hand-designed
> heuristics such as GHCEVS?

This project does **not** start from a clustering produced by GHCEVS. GHCEVS is
run separately as an end-to-end baseline on the same input graphs.

## Status (2026-11-27)

M0 passed (N15). M1 passed (N16 result: 0.63% above the optimum, 57 wins / 0
losses vs greedy). M2 code is ready (N17: fresh vs from-M1 vs zero-shot at
20-40 vertices): run `nohup bash scripts/m2.sh > results/m2_run.log 2>&1 &` on
the PC (needs `checkpoints/m1/best.pt` there).

## Layout

| Path | Purpose |
|---|---|
| `METHODOLOGY.md` | Current research and game specification |
| `DECISIONS.md` | Decisions specific to this approach |
| `src/direct_conflict_rl/env.py` | The game (state, candidates, step, budget rule) |
| `src/direct_conflict_rl/replay.py` | Independent checker of episodes + cost formula |
| `src/direct_conflict_rl/policies.py` | Random and greedy conflict players |
| `src/direct_conflict_rl/mdp_search.py` | Best possible play on tiny graphs |
| `src/direct_conflict_rl/model.py`, `dqn.py` | Q-network and DQN agent |
| `src/direct_conflict_rl/reused/` | GHCEVS, exact solver, generators copied from the old project |
| `tests/` | `python3 -m tests.test_env` |
| `experiments/`, `configs/`, `scripts/` | Runs per checkpoint: `scripts/m0.sh`, `m1.sh`, `m2.sh` (each starts with how to run it) |
| `results/` | CSV and log files of runs |

## Boundary with the previous project

Code may later be copied deliberately from `ghcevs_improvement` when it is
generic and verified, such as graph generators or exact evaluation tools.
The old RL environment, checkpoints, and result files are not part of this
methodology.
