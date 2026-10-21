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

import networkx as nx
import numpy as np

from src.generators import make
from src.rl.env import SplitEnv, get_problem


def sample_graph(rng, specs):
    """specs: list of dicts like {"gen": "er", "n": [20, 40], "p": [0.3, 0.5]};
    a two-number list means 'uniform in this range' (an integer range for n and
    when both ends are integers, e.g. BA's m). Extra kinds [D52]:
      {"gen": "lfr", "n": [40, 40], "on_frac": 0.2, ...}   LFR with N = n, on = on_frac * n
      {"gen": "pace", "split": "train"}                    a PACE graph of the training
        split (configs/pace_split.json) with randomly permuted vertex ids."""
    spec = dict(specs[int(rng.integers(len(specs)))])
    gen = spec.pop("gen")
    if gen == "pace":
        return _pace_train_graph(rng, spec)
    lo, hi = spec.pop("n")
    params = {"n": int(rng.integers(lo, hi + 1))}
    for k, v in spec.items():
        if not isinstance(v, list):
            params[k] = v
        elif all(isinstance(x, int) for x in v):
            params[k] = int(rng.integers(v[0], v[1] + 1))
        else:
            params[k] = float(rng.uniform(v[0], v[1]))
    if gen == "lfr":
        params["N"] = params.pop("n")
        params["on"] = round(params.pop("on_frac") * params["N"])
    return make(gen, int(rng.integers(1 << 30)), **params).graph


def _pace_train_graph(rng, spec):
    """Only the 'train' part may be drawn, so validation/test graphs never reach training."""
    from src.generators.pace import load_split, pace_graph
    if spec.get("split", "train") != "train":
        raise ValueError("training may only draw PACE graphs from the 'train' split")
    names = load_split()["train"]
    G = pace_graph(names[int(rng.integers(len(names)))])
    perm = rng.permutation(G.number_of_nodes()).tolist()
    H = nx.empty_graph(G.number_of_nodes())
    H.add_edges_from((perm[u], perm[v]) for u, v in G.edges())
    return H


def play_steps(G, policy, start_clusters, episode_factor=2.0, seed=0, problem="cevs"):
    """One game; returns (k of the cleaned best family, family, steps).
    The game version (A or B) follows the player's `mode`."""
    problem = get_problem(problem)
    env = SplitEnv(G, problem=problem, episode_factor=episode_factor, start_clusters=start_clusters,
                   seed=seed, mode=getattr(policy, "mode", "vertex"))
    obs, done = env.reset(), False
    while not done:
        r = env.step(policy.act(obs))
        obs, done = r.obs, r.done
    k, fam = problem.finish(G, env.best_family)
    return k, fam, env.t


def play_time(G, make_policy, start_clusters, seconds, episode_factor=2.0, seed=0, problem="cevs"):
    """Repeated games until `seconds` have passed (checked every step).
    make_policy(i) returns the player for game i. Returns (k, family, games, steps)."""
    problem = get_problem(problem)
    t_end = time.perf_counter() + seconds
    best_fam = list(start_clusters)
    best_k = problem.full_cost(G, best_fam)
    games = steps = 0
    rng = np.random.default_rng(seed)
    while time.perf_counter() < t_end:
        policy = make_policy(games)
        env = SplitEnv(G, problem=problem, episode_factor=episode_factor, start_clusters=best_fam,
                       seed=int(rng.integers(1 << 30)), mode=getattr(policy, "mode", "vertex"))
        obs, done = env.reset(), False
        while not done and time.perf_counter() < t_end:
            r = env.step(policy.act(obs))
            obs, done = r.obs, r.done
            steps += 1
        games += 1
        k, fam = problem.finish(G, env.best_family)
        if k < best_k:
            best_k, best_fam = k, fam
    return best_k, best_fam, games, steps
