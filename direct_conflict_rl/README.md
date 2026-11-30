# Direct RL for Cluster Editing with Vertex Splitting

Research question:

> Starting from the original graph, can reinforcement learning make better
> vertex-splitting and conflict-resolution decisions than hand-designed
> heuristics such as GHCEVS?

This project does **not** start from a clustering produced by GHCEVS. GHCEVS is
run separately as an end-to-end baseline on the same input graphs.

## Status (2026-11-30)

One RL framework for three vertex-splitting problems (N18): CEVS, split-only
clustering and 2-club clustering share the game core, network and training;
only a plug-in changes (`src/direct_conflict_rl/problems.py`; a plug-in may add
safe reductions, N20). CEVS: M0-M2 passed (N15-N17). N18: M0 + M1 passed for
all three. M3 (N19): CEVS beats GHCEVS and 2-club beats 2CCEDVS up to 200
vertices; split-only loses to the greedy clique cover on sparse graphs (where
that cover is optimal). N20: one condition for all three problems
(overlapping clusters), split-only safe reduction, test-time sampling:
`nohup bash scripts/n20.sh > results/n20_run.log 2>&1 &` on the PC.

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
