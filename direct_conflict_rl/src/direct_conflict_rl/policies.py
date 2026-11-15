"""
Players without learning, used as references inside the same game:

RandomPolicy   picks an operation type at random among the types that have a
               candidate, then a candidate of that type at random.
GreedyPolicy   picks the candidate that removes the most conflict triples
               (ties: random, or the first one when no rng is given).
"""
from __future__ import annotations

import numpy as np

from direct_conflict_rl.env import ConflictEnv


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env: ConflictEnv) -> int:
        c = env.candidates()
        kind = self.rng.choice(np.unique(c.kind))
        return int(self.rng.choice(np.flatnonzero(c.kind == kind)))


class GreedyPolicy:
    def __init__(self, seed=None):
        self.rng = None if seed is None else np.random.default_rng(seed)

    def act(self, env: ConflictEnv) -> int:
        c = env.candidates()
        best = np.flatnonzero(c.dconf == c.dconf.min())
        return int(best[0] if self.rng is None else self.rng.choice(best))


def run_episode(env: ConflictEnv, policy) -> float:
    """Play env to the end. Returns the return (= -env.k)."""
    total = 0.0
    while not env.done:
        reward, _ = env.step(policy.act(env))
        total += reward
    return total
