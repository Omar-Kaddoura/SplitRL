"""
Exact CEVS solver (small graphs) as an ILP over overlapping clusters [D18].

A solution = a family of clusters; vertex v may be in m_v >= 1 of them.
With c_uv = #clusters containing both u and v and e_uv = [uv in E]:

    k = sum_v (m_v - 1) + sum_{u<v} |c_uv - e_uv|

is both a lower bound for every op sequence that ends in these clusters and
achievable (src.generators.base.certificate builds the sequence), so the
optimum of this ILP is the optimal CEVS k. See DECISIONS.md D18-D19.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Optional

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from direct_conflict_rl.reused.generators.base import certificate


@dataclass
class ExactResult:
    k: Optional[int]            # best solution found (None if none)
    optimal: bool               # proven optimal within the time limit
    lower_bound: float
    clusters: Optional[list]    # frozensets of original vertices
    ops: Optional[list]         # replayable op list with len(ops) == k
    n_split: Optional[int]
    runtime: float
    slots: int                  # K = number of cluster slots in the model
    slots_used: Optional[int]
    status: str = ""            # solver message (why it stopped)


def cevs_cost(G, clusters):
    """k of a cluster family (the formula above)."""
    n = G.number_of_nodes()
    m = [0] * n
    c = {}
    for C in clusters:
        for v in C:
            m[v] += 1
        for a, b in itertools.combinations(sorted(C), 2):
            c[a, b] = c.get((a, b), 0) + 1
    edges = {tuple(sorted(e)) for e in G.edges()}
    return (sum(x - 1 for x in m)
            + sum(1 for e in edges if e not in c)
            + sum(cnt - (e in edges) for e, cnt in c.items()))


def _clean(clusters):
    """Drop empty and duplicate clusters and single-vertex memberships of
    vertices that are also elsewhere. Each strictly lowers k, so an optimal
    solution never has them; only time-limited solutions change."""
    out = list(dict.fromkeys(C for C in clusters if C))
    count = {}
    for C in out:
        for v in C:
            count[v] = count.get(v, 0) + 1
    return [C for C in out if len(C) >= 2 or count[next(iter(C))] == 1]


def solve_ilp(G, slots=None, time_limit=600, upper_bound=None) -> ExactResult:
    """G: networkx graph with nodes 0..n-1. slots: max #clusters (default n)
    [D19]. upper_bound: optional known k (e.g. from GHCEVS) added as a cut."""
    t0 = time.perf_counter()
    n = G.number_of_nodes()
    assert sorted(G.nodes()) == list(range(n))
    K = slots or n
    pairs = list(itertools.combinations(range(n), 2))
    edges = [p for p in pairs if G.has_edge(*p)]
    eidx = {p: i for i, p in enumerate(edges)}

    # variables: y[v,k] | z[p,k] (both of pair p in cluster k) | d[e] (edge e deleted)
    ny, nz, nd = n * K, len(pairs) * K, len(edges)
    Y = lambda v, k: v * K + k
    Z = lambda i, k: ny + i * K + k
    D = lambda e: ny + nz + e
    nvar = ny + nz + nd

    cost = np.zeros(nvar)
    cost[:ny] = 1.0                                   # memberships (minus n below)
    cost[ny:ny + nz] = 1.0                            # every shared cluster counts +1
    cost[ny + nz:] = 2.0                              # edge: c - 1 + 2*[c == 0]
    const = -n - len(edges)

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, h):
        nonlocal r
        for col, val in entries:
            rows.append(r); cols.append(col); vals.append(val)
        lo.append(l); hi.append(h)
        r += 1

    for v in range(n):                                # every vertex in >= 1 cluster
        add([(Y(v, k), 1) for k in range(K)], 1, np.inf)
    for i, (a, b) in enumerate(pairs):
        for k in range(K):
            add([(Y(a, k), 1), (Y(b, k), 1), (Z(i, k), -1)], -np.inf, 1)  # z >= ya+yb-1
            if (a, b) in eidx:                        # edges: z can't be faked up
                add([(Z(i, k), 1), (Y(a, k), -1)], -np.inf, 0)
                add([(Z(i, k), 1), (Y(b, k), -1)], -np.inf, 0)
        if (a, b) in eidx:                            # d = 1 if no shared cluster
            add([(D(eidx[a, b]), 1)] + [(Z(i, k), 1) for k in range(K)], 1, np.inf)
    for k in range(K - 1):                            # symmetry: sizes non-increasing
        add([(Y(v, k), 1) for v in range(n)] + [(Y(v, k + 1), -1) for v in range(n)], 0, np.inf)
    if upper_bound is not None:
        add([(j, cost[j]) for j in range(nvar)], -np.inf, upper_bound - const)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nvar),
               bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
    runtime = time.perf_counter() - t0
    lb = (getattr(res, "mip_dual_bound", None) or -np.inf) + const
    if res.x is None:
        return ExactResult(None, False, lb, None, None, None, runtime, K, None, res.message)

    y = np.round(res.x[:ny]).reshape(n, K)
    clusters = [frozenset(np.flatnonzero(y[:, k]).tolist()) for k in range(K)]
    k_ilp = int(round(res.fun + const))
    assert cevs_cost(G, [C for C in clusters if C]) == k_ilp, "ILP objective != cost formula"
    clusters = _clean(clusters)
    k_val = cevs_cost(G, clusters)
    optimal = res.status == 0
    assert k_val <= k_ilp and (k_val == k_ilp or not optimal)
    ops = certificate(G, clusters)
    assert len(ops) == k_val, "certificate length != cost formula"
    return ExactResult(k=k_val, optimal=optimal, lower_bound=k_val if optimal else lb,
                       clusters=clusters, ops=ops,
                       n_split=sum(o[0] == "split" for o in ops), runtime=runtime,
                       slots=K, slots_used=len(clusters), status=res.message)
