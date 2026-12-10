"""
Random graph families used by Li et al. (ER, BA, WS). No ground truth.
"""
from __future__ import annotations

import networkx as nx

from direct_conflict_rl.reused.generators.base import Instance


def er(n, p, connected=False, seed=0) -> Instance:
    """connected=True resamples (seeds seed*1000, seed*1000+1, ...) until the
    graph is connected, as in Li et al."""
    for t in range(1000):
        G = nx.gnp_random_graph(n, p, seed=seed * 1000 + t if connected else seed)
        if not connected or nx.is_connected(G):
            break
    else:
        raise RuntimeError(f"no connected ER graph for n={n}, p={p}")
    return Instance(f"er_n{n}_s{seed}", "er", seed, dict(n=n, p=p, connected=connected), G)


def ba(n, m, seed=0) -> Instance:
    G = nx.barabasi_albert_graph(n, m, seed=seed)
    return Instance(f"ba_n{n}_s{seed}", "ba", seed, dict(n=n, m=m), G)


def ws(n, k, p, seed=0) -> Instance:
    G = nx.watts_strogatz_graph(n, k, p, seed=seed)
    return Instance(f"ws_n{n}_s{seed}", "ws", seed, dict(n=n, k=k, p=p), G)
