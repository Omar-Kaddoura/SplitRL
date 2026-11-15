# RL for Vertex Splitting

This repository contains two deliberately separate research projects.

| Directory | Purpose |
|---|---|
| `ghcevs_improvement/` | Archived, complete implementation of the GHCEVS-initialized RL-guided local-search approach, including experiments and results. |
| `direct_conflict_rl/` | New approach in which RL starts from the original graph and directly chooses add, delete, or split operations. |

The two projects must not share experiment outputs or checkpoints. Run commands
from the directory of the intended project.

## Existing project

```bash
cd ghcevs_improvement
python3 -m tests.test_env
```

## New project

The new project is currently at the methodology and implementation-skeleton
stage. See `direct_conflict_rl/METHODOLOGY.md` before adding code.
