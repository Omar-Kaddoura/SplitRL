"""
Best-of-N randomized GHCEVS [D23]: run GHCEVS N times, each time picking a
uniformly random conflict triple at every step, and keep the smallest k.
Run 0 is the deterministic GHCEVS, so best-of-N is never worse than GHCEVS.
"""
from __future__ import annotations

import random
import time

from src.heuristics.ghcevs import ghcevs


def best_of_n(G, n=10, seed=0, time_budget=None, **kw):
    """Returns (best Result, number of runs done). Stops after n runs or when
    time_budget seconds have passed (at least one run is always done)."""
    t0 = time.perf_counter()
    best = ghcevs(G, **kw)
    runs = 1
    rng = random.Random(seed)
    while runs < n and (time_budget is None or time.perf_counter() - t0 < time_budget):
        res = ghcevs(G, rng=random.Random(rng.randrange(2**32)), **kw)
        runs += 1
        if res.k < best.k:
            best = res
    best.runtime = time.perf_counter() - t0
    return best, runs
