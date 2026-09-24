"""
Common instance type + the ground-truth certificate (upper bound on k).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx


@dataclass
class Instance:
    name: str
    family: str
    seed: int
    params: dict
    graph: nx.Graph                       # nodes 0..n-1
    communities: Optional[list] = None    # ground truth, list of frozensets
    k_upper: Optional[int] = None         # ops of the certificate below
    cert_ops: Optional[list] = field(default=None, repr=False)


def union_of_cliques(n, communities):
    G = nx.empty_graph(n)
    for C in communities:
        G.add_edges_from(itertools.combinations(sorted(C), 2))
    return G


def certificate(G, communities):
    """Explicit CEVS solution that turns G into the ground truth: one clique
    per community, with one copy of each vertex per community it is in.

    Steps: (1) flip every pair where G differs from the union of the
    community cliques; (2) peel each vertex in m >= 2 communities into m
    copies with m - 1 splits; a neighbour that shares two or more of those
    communities stays with one copy and gets an extra edge to the other.
    Returns the op list (src.core.replay format). Its length is an upper
    bound on the optimal k. Every vertex must be in >= 1 community; a
    single-vertex community is allowed only if that vertex has no other.
    """
    n = G.number_of_nodes()
    mem = {v: set() for v in range(n)}
    for c, C in enumerate(communities):
        for v in C:
            mem[v].add(c)
    assert all(mem.values()), "every vertex needs a community"
    assert all(len(C) >= 2 or len(mem[next(iter(C))]) == 1 for C in communities), \
        "a single-vertex community is only allowed for a vertex with no other community"

    U = union_of_cliques(n, communities)
    ops = []
    for a, b in sorted(map(sorted, G.edges())):
        if not U.has_edge(a, b):
            ops.append(("del", a, b))
    for a, b in sorted(map(sorted, U.edges())):
        if not G.has_edge(a, b):
            ops.append(("add", a, b))

    # Invariant: x ~ y  <=>  S[x] & S[y] != {}, where S[x] = communities that
    # current vertex x still stands for.
    adj = {v: set(U[v]) for v in U}
    S = {v: set(mem[v]) for v in U}
    nxt = n
    for v in range(n):
        r = v
        for c in sorted(mem[v])[:-1]:
            a, b = nxt, nxt + 1
            nxt += 2
            rest = S[r] - {c}
            N1 = {y for y in adj[r] if c in S[y]}
            N2 = adj[r] - N1
            late = []                      # edges to add after the split
            if not N2:                     # nested communities: keep both sides non-empty
                y = min(y for y in N1 if S[y] & rest)
                N1.discard(y); N2.add(y)
                late.append((a, y))
            for y in adj.pop(r):
                adj[y].discard(r)
            adj[a], adj[b] = set(N1), set(N2)
            for y in N1:
                adj[y].add(a)
            for y in N2:
                adj[y].add(b)
            S[a], S[b] = {c}, S.pop(r) - {c}
            ops.append(("split", r, a, b, tuple(sorted(N1)), tuple(sorted(N2))))
            late += [(b, y) for y in sorted(N1) if S[y] & S[b]]  # y shares another community
            for x, y in late:
                adj[x].add(y); adj[y].add(x)
                ops.append(("add", x, y))
            r = b
    return ops
