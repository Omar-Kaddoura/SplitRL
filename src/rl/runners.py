"""
Helpers shared by RL training and evaluation (Phase 2, M2) [D42].

- sample_graph: draw a graph from a list of generator specs in a config.
- play_steps:   one game of T = episode_factor * n steps from a start family.
- play_time:    keep playing games until a wall-clock budget is used up; each
                new game starts from the best family found so far. This is how
                game players are compared with time-budgeted methods (local
                search, best-of-N) at equal time.
"""
from __future__ import annotations

import time

import numpy as np

from src.exact.ilp import _clean, cevs_cost
from src.generators import make
from src.rl.env import SplitEnv


def sample_graph(rng, specs):
    """specs: list of dicts like {"gen": "er", "n": [20, 40], "p": [0.3, 0.5]};
    a two-number list means 'uniform in this range' (integer range for n)."""
    spec = dict(specs[int(rng.integers(len(specs)))])
    gen = spec.pop("gen")
    lo, hi = spec.pop("n")
    params = {"n": int(rng.integers(lo, hi + 1))}
    for k, v in spec.items():
        params[k] = float(rng.uniform(v[0], v[1])) if isinstance(v, list) else v
    return make(gen, int(rng.integers(1 << 30)), **params).graph


def _finish(G, family):
    fam = _clean(family)
    return cevs_cost(G, fam), fam


def play_steps(G, policy, start_clusters, episode_factor=2.0, seed=0):
    """One game; returns (k of the cleaned best family, family, steps).
    The game version (A or B) follows the player's `mode`."""
    env = SplitEnv(G, episode_factor=episode_factor, start_clusters=start_clusters, seed=seed,
                   mode=getattr(policy, "mode", "vertex"))
    obs, done = env.reset(), False
    while not done:
        r = env.step(policy.act(obs))
        obs, done = r.obs, r.done
    k, fam = _finish(G, env.best_family)
    return k, fam, env.t


def play_time(G, make_policy, start_clusters, seconds, episode_factor=2.0, seed=0):
    """Repeated games until `seconds` have passed (checked every step).
    make_policy(i) returns the player for game i. Returns (k, family, games, steps)."""
    t_end = time.perf_counter() + seconds
    best_fam = list(start_clusters)
    best_k = cevs_cost(G, best_fam)
    games = steps = 0
    rng = np.random.default_rng(seed)
    while time.perf_counter() < t_end:
        policy = make_policy(games)
        env = SplitEnv(G, episode_factor=episode_factor, start_clusters=best_fam,
                       seed=int(rng.integers(1 << 30)), mode=getattr(policy, "mode", "vertex"))
        obs, done = env.reset(), False
        while not done and time.perf_counter() < t_end:
            r = env.step(policy.act(obs))
            obs, done = r.obs, r.done
            steps += 1
        games += 1
        k, fam = _finish(G, env.best_family)
        if k < best_k:
            best_k, best_fam = k, fam
    return best_k, best_fam, games, steps
