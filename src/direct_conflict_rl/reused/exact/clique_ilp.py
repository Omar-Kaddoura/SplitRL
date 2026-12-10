"""
Exact split-only optimum (Cluster Vertex Splitting, inclusive splits) as an
edge clique cover ILP. Adapted from the author's earlier GHCEVS-based project (cluster_vertex_splitting.py)
(`exact`, the planning-chat code; checked there against brute force), with a
time limit and a cap on the number of cliques (N18).

Choose cliques of G (size >= 2) covering every edge, minimising
sum_v (#chosen cliques containing v - 1) = sum_C |C| - #non-isolated vertices.
"""
from __future__ import annotations

import itertools
import time

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def solve_split_only(G: nx.Graph, time_limit=60, max_cliques=None):
    """(k, proven). Raises RuntimeError if G has more than max_cliques cliques
    or listing them exceeds the time limit. k is None if no solution was found."""
    t0 = time.perf_counter()
    if G.number_of_edges() == 0:
        return 0, True
    cl = []
    for c in nx.enumerate_all_cliques(G):
        if len(c) >= 2:
            cl.append(c)
            if max_cliques and len(cl) > max_cliques:
                raise RuntimeError("too many cliques")
            if len(cl) % 10_000 == 0 and time.perf_counter() - t0 > time_limit:
                raise RuntimeError("clique listing hit the time limit")
    eidx = {tuple(sorted(e)): i for i, e in enumerate(G.edges())}
    M = lil_matrix((len(eidx), len(cl)))
    for j, c in enumerate(cl):
        for u, v in itertools.combinations(c, 2):
            M[eidx[tuple(sorted((u, v)))], j] = 1
    cost = np.array([len(c) for c in cl], float)
    left = max(1.0, time_limit - (time.perf_counter() - t0))
    r = milp(cost, constraints=LinearConstraint(M.tocsr(), lb=1), integrality=np.ones(len(cl)),
             bounds=Bounds(0, 1), options={"time_limit": left})
    if r.x is None:
        return None, False
    base = sum(1 for v in G if G.degree(v) > 0)
    chosen = [cl[j] for j in np.flatnonzero(np.round(r.x))]
    k = sum(len(c) for c in chosen) - base
    return int(k), r.status == 0
