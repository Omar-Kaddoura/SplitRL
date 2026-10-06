"""Non-learned players for the SplitEnv game, used as comparisons [D40].

- RandomPolicy: picks a uniformly random vertex that has a move.
- GreedyPolicy: the unguided search inside the same game (the ablation of
  the learned agent): picks the vertex whose best move gains most; to avoid
  cycling it skips vertices chosen in the last `tabu` steps; ties broken at
  random.
"""
from __future__ import annotations

import numpy as np


class RandomPolicy:
    mode = "vertex"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        idx = np.flatnonzero(obs["mask"])
        return int(self.rng.choice(idx)) if len(idx) else 0


class GreedyPolicy:
    """eps > 0: with probability eps pick a random vertex with a move instead
    (used to build a varied set of greedy players, D44)."""
    mode = "vertex"

    def __init__(self, tabu=5, seed=0, eps=0.0):
        self.tabu, self.eps = tabu, eps
        self.rng = np.random.default_rng(seed)
        self.recent = []

    def act(self, obs):
        if self.eps > 0 and self.rng.random() < self.eps:
            idx = np.flatnonzero(obs["mask"])
            if len(idx):
                v = int(self.rng.choice(idx))
                self.recent = (self.recent + [v])[-self.tabu:] if self.tabu > 0 else []
                return v
        gain = obs["x"][:, 2].astype(float).copy()          # best gain of any move
        gain[~obs["mask"]] = -np.inf
        for v in self.recent:
            gain[v] = -np.inf
        if not np.isfinite(gain).any():                       # everything tabu: drop the tabu list
            gain = obs["x"][:, 2].astype(float).copy()
            gain[~obs["mask"]] = -np.inf
        best = np.flatnonzero(gain == gain.max())
        v = int(self.rng.choice(best))
        self.recent = (self.recent + [v])[-self.tabu:] if self.tabu > 0 else []   # list[-0:] would keep all
        return v


def run_episode(env, policy):
    """Play one episode; returns (result dict, total reward, list of costs)."""
    obs = env.reset()
    total, costs, done = 0.0, [env.st.cost], False
    while not done:
        r = env.step(policy.act(obs))
        obs, done = r.obs, r.done
        total += r.reward
        costs.append(r.info["cost"])
    return env.result(), total, costs
