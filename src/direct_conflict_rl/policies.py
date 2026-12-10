"""
Players without learning, used as references inside the same game:

RandomPolicy   picks an operation type at random among the types that have a
               candidate, then a candidate of that type at random.
GreedyPolicy   picks the candidate that removes the most conflict triples
               (ties: random, or the first one when no rng is given).
"""
from __future__ import annotations

import numpy as np

from direct_conflict_rl.game import SplitGame


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env: SplitGame) -> int:
        c = env.candidates()
        kind = self.rng.choice(np.unique(c.kind))
        return int(self.rng.choice(np.flatnonzero(c.kind == kind)))


class GreedyPolicy:
    def __init__(self, seed=None):
        self.rng = None if seed is None else np.random.default_rng(seed)

    def act(self, env: SplitGame) -> int:
        c = env.candidates()
        best = np.flatnonzero(c.dconf == c.dconf.min())
        return int(best[0] if self.rng is None else self.rng.choice(best))


class BiasedGreedyPolicy:
    """N24: the greedy with a penalty per operation type: picks the lowest
    dconf + bias[type] * n0 (bias = (add, delete, split) in conflicts per original
    vertex; ties: random, or the first one when no rng is given). (0, 0, 0) is the
    in-game greedy. On dense real graphs the in-game greedy can chain additions
    until the budget rule (N24); a small add penalty avoids that. The move is the
    best of its type, so it is always on the short list of cevs_top."""
    def __init__(self, bias=(0.0, 0.0, 0.0), seed=None):
        self.bias = np.asarray(bias, dtype=float)
        self.rng = None if seed is None else np.random.default_rng(seed)

    def act(self, env: SplitGame) -> int:
        c = env.candidates()
        # candidate feature 0 is dconf / n0: the same numbers as api.base_index (exact ties alike)
        s = c.feat[:, 0].astype(np.float64) + self.bias[c.kind.astype(np.int64)]
        best = np.flatnonzero(s == s.min())
        return int(best[0] if self.rng is None else self.rng.choice(best))


def run_episode(env: SplitGame, policy) -> float:
    """Play env to the end. Returns the return (= -env.k)."""
    total = 0.0
    while not env.done:
        reward, _ = env.step(policy.act(env))
        total += reward
    return total
