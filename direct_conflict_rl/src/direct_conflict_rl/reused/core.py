"""
Shared CEVS graph utilities (used by heuristics, exact solvers, RL env).

A graph is an adjacency dict {vertex: set(neighbors)} with integer vertices.
Split copies get fresh ids; `origin` maps every current vertex to the
original vertex it came from.
"""
from __future__ import annotations

import itertools

import networkx as nx


def from_nx(G: nx.Graph) -> dict[int, set[int]]:
    """Copy a networkx graph into an adjacency dict (vertices relabelled 0..n-1
    in sorted order if they are not already ints)."""
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adj = {i: set() for i in range(len(nodes))}
    for a, b in G.edges():
        if a != b:
            adj[idx[a]].add(idx[b])
            adj[idx[b]].add(idx[a])
    return adj


def to_nx(adj: dict[int, set[int]]) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(adj)
    G.add_edges_from((u, v) for u in adj for v in adj[u] if u < v)
    return G


def conflict_triples(adj):
    """Yield all conflict triples (u, v, w): uv, vw edges, uw non-edge, u < w.
    Deterministic order: by center v, then (u, w) lexicographically."""
    for v in sorted(adj):
        for u, w in itertools.combinations(sorted(adj[v]), 2):
            if w not in adj[u]:
                yield (u, v, w)


def first_conflict_triple(adj):
    return next(conflict_triples(adj), None)


def is_cluster_graph(adj) -> bool:
    return first_conflict_triple(adj) is None


def clusters(adj, origin=None):
    """Connected components (cliques in a cluster graph), mapped to original
    vertices if `origin` is given. Returns a list of frozensets."""
    seen, out = set(), []
    for s in sorted(adj):
        if s in seen:
            continue
        comp, stack = set(), [s]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(adj[x] - comp)
        seen |= comp
        out.append(frozenset(origin[x] for x in comp) if origin else frozenset(comp))
    return out


def replay(adj0, ops):
    """Apply an operation list to a copy of adj0; returns (adj, origin).
    ops: ("add", u, w) | ("del", u, v) | ("split", v, v1, v2, N1, N2)."""
    adj = {x: set(n) for x, n in adj0.items()}
    origin = {x: x for x in adj}
    for op in ops:
        if op[0] == "add":
            _, a, b = op
            assert a != b and b not in adj[a], op
            adj[a].add(b); adj[b].add(a)
        elif op[0] == "del":
            _, a, b = op
            assert b in adj[a], op
            adj[a].discard(b); adj[b].discard(a)
        elif op[0] == "split":
            _, v, v1, v2, N1, N2 = op
            assert v1 not in adj and v2 not in adj, op
            assert set(N1) | set(N2) == adj[v] and not set(N1) & set(N2), op
            for x in adj.pop(v):
                adj[x].discard(v)
            adj[v1], adj[v2] = set(N1), set(N2)
            for x in N1:
                adj[x].add(v1)
            for x in N2:
                adj[x].add(v2)
            origin[v1] = origin[v2] = origin.pop(v)
        else:
            raise ValueError(op)
    return adj, origin


def check_legal(adj0, ops, strict=True):
    """Replay ops and check every op is legal: adds/deletes change a real
    non-edge/edge, and every split has two non-empty sides that partition
    N(v). strict=True also requires the split to separate a conflict pair:
    some u in N(v1), w in N(v2) with uw not an edge. Returns final (adj, origin)."""
    adj = {x: set(n) for x, n in adj0.items()}
    for op in ops:
        if op[0] == "split":
            _, v, _, _, N1, N2 = op
            assert N1 and N2, f"split with an empty side: {op}"
            if strict:
                assert any(w not in adj[u] for u in N1 for w in N2), f"split resolves no conflict: {op}"
        adj, _ = replay(adj, [op])
    return replay(adj0, ops)
