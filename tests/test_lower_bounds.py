"""Tests for the CEVS lower bound. Run: python3 -m tests.test_lower_bounds  (or pytest)."""
import itertools
import json
import random
from pathlib import Path

import networkx as nx
import numpy as np

from src.exact.cover_ilp import solve_cover
from src.exact.lower_bounds import _price_exact, _w, cevs_lower_bound
from src.generators import from_config
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/generators.json").read_text())


def test_exact_pricing_matches_brute_force():
    """The pruned MILP pricing finds the true best set (checked over all subsets)."""
    rng = np.random.default_rng(0)
    for t in range(40):
        n = int(rng.integers(3, 9))
        G = nx.gnp_random_graph(n, float(rng.uniform(0.3, 0.9)), seed=t)
        edges = sorted(tuple(sorted(e)) for e in G.edges())
        mu = rng.uniform(0, 4, n)
        pi = rng.uniform(0, 2, len(edges))
        eidx = {e: i for i, e in enumerate(edges)}
        best = max(sum(mu[v] for v in C) - _w(C) + sum(pi[eidx[e]] for e in itertools.combinations(C, 2) if e in eidx)
                   for r in range(1, n + 1) for C in itertools.combinations(range(n), r))
        _, val, ub = _price_exact(n, edges, mu, pi, time_limit=30)
        assert abs(max(val, 0) - max(best, 0)) < 1e-6 and ub >= best - 1e-6, (t, val, best)


def test_bound_never_exceeds_optimum():
    rng = random.Random(1)
    for t in range(25):
        G = nx.gnp_random_graph(rng.randint(4, 14), rng.choice([0.2, 0.4, 0.6]), seed=100 + t)
        opt = solve_cover(G).k
        r = cevs_lower_bound(G, time_limit=30, pricing_time=10)
        assert 0 <= r.lb <= opt, (t, r.lb, opt)


def test_bound_is_tight_on_presets():
    for fam in CFG["families"]:
        G = from_config(CFG, fam, 20, 0).graph
        opt = solve_cover(G).k
        ls = local_search(G, ghcevs(G).clusters, time_budget=1, max_iters=50, seed=0)
        r = cevs_lower_bound(G, init_clusters=ls.clusters, ub=ls.k, time_limit=120, pricing_time=30)
        assert r.lb <= opt
        assert r.converged and r.lb == opt, (fam, r.lb, opt)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
