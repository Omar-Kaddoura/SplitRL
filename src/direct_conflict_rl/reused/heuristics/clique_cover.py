"""
Split-only clustering (Cluster Vertex Splitting, Firbas et al. 2024) as an
edge clique cover [D60]: choose cliques of G that cover every edge; the cost
is the number of inclusive vertex splits needed,

    k = sum_v (#cliques containing v - 1)     (vertices in no clique count 0).

Heuristics (no published heuristic exists; Firbas et al. give complexity
results only): a greedy cover (largest number of new edges first), redundant
memberships pruned, and a time-budgeted best-of-N of randomised greedy covers.
The greedy is the planning-chat code of src/cluster_vertex_splitting.py,
changed to return the cover.
"""
from __future__ import annotations

import itertools
import random
import time

import networkx as nx


def _e(u, v):
    return (u, v) if u < v else (v, u)


def cover_cost(G, cover):
    """k of a cover; fails if a cluster is not a clique or an edge is uncovered."""
    m = {}
    covered = set()
    for K in cover:
        if len(K) < 2:
            continue
        for u, v in itertools.combinations(sorted(K), 2):
            assert G.has_edge(u, v), f"cluster {sorted(K)} is not a clique"
            covered.add((u, v))
        for v in K:
            m[v] = m.get(v, 0) + 1
    assert all(_e(u, v) in covered for u, v in G.edges()), "an edge is not covered"
    return sum(c - 1 for c in m.values())


def prune(G, cover):
    """Drop duplicate clusters and redundant memberships (v in K whose every pair
    in K is also covered by another cluster); each drop lowers k by at least 1."""
    cover = [set(K) for K in dict.fromkeys(frozenset(K) for K in cover if len(K) >= 2)]
    changed = True
    while changed:
        changed = False
        for i, K in enumerate(cover):
            for v in sorted(K):
                if len(K) >= 2 and all(any(j != i and v in C and u in C for j, C in enumerate(cover))
                                       for u in K if u != v):
                    K.discard(v)
                    changed = True
        cover = [K for K in cover if len(K) >= 2]
    return [frozenset(K) for K in cover]


def greedy_cover(G, mode="max", rnd=None):
    """Greedy clique cover from G's maximal cliques, pruned.
    mode='max': the clique covering most new edges; 'ratio': new edges per extra copy.
    rnd (random.Random): randomised choices, for best-of-N."""
    U = {_e(*e) for e in G.edges()}
    cover, seen = [], set()
    maxcl = [set(c) for c in nx.find_cliques(G) if len(c) >= 2]
    while U:
        best, bs = None, None
        cands = maxcl[:]
        if rnd:
            rnd.shuffle(cands)
        for K in cands:
            K = set(K)
            while True:                                # trim vertices with no uncovered edge inside K
                keep = {v for v in K if any(_e(v, u) in U for u in K if u != v)}
                if keep == K:
                    break
                K = keep
            new = sum(1 for u, v in itertools.combinations(K, 2) if _e(u, v) in U)
            if new == 0:
                continue
            extra = sum(1 for v in K if v in seen)
            s = new if mode == "max" else new / (extra + 0.5)
            if rnd:
                s *= 1 + 0.3 * rnd.random()
            if bs is None or s > bs:
                bs, best = s, K
        cover.append(best)
        seen |= best
        U -= {_e(u, v) for u, v in itertools.combinations(best, 2)}
    return prune(G, cover)


def best_of_n(G, time_budget, seed=0):
    """Randomised greedy covers until time_budget seconds have passed (at least one);
    returns (k, cover) of the best."""
    rnd = random.Random(seed)
    t_end = time.perf_counter() + time_budget
    best = None
    while best is None or time.perf_counter() < t_end:
        cov = greedy_cover(G, "ratio", rnd)
        k = cover_cost(G, cov)
        if best is None or k < best[0]:
            best = (k, cov)
    return best
