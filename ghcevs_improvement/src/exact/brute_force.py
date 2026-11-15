"""
Brute-force CEVS by breadth-first search over operation sequences (tiny
graphs only). Independent of the ILP's cost formula: used to validate it.

A state is a graph whose vertices are copies (origin, j). Copies of the same
origin are interchangeable, so states are canonicalized over permutations
of copy indices within each origin.
"""
from __future__ import annotations

import itertools
import time


def _canon(state):
    """state = (nodes, edges); nodes are (origin, j), edges frozensets of 2 nodes.
    Copy indices are renumbered 0..m-1 per origin; the minimum over all such
    renumberings is the canonical key."""
    nodes, edges = state
    groups = {}
    for o, j in sorted(nodes):
        groups.setdefault(o, []).append(j)
    items = sorted(groups.items())
    best = None
    for perms in itertools.product(*(itertools.permutations(range(len(js))) for _, js in items)):
        ren = {(o, j): (o, p[i]) for (o, js), p in zip(items, perms) for i, j in enumerate(js)}
        key = (tuple(sorted(ren[x] for x in nodes)),
               tuple(sorted(tuple(sorted(ren[x] for x in e)) for e in edges)))
        if best is None or key < best:
            best = key
    return best


def _adj(state):
    nodes, edges = state
    adj = {x: set() for x in nodes}
    for e in edges:
        a, b = tuple(e)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def _is_cluster(adj):
    return all(w in adj[u] for v in adj for u, w in itertools.combinations(adj[v], 2))


def _moves(state, strict):
    nodes, edges = state
    adj = _adj(state)
    for a, b in itertools.combinations(sorted(nodes), 2):
        e = frozenset((a, b))
        yield nodes, (edges - {e} if e in edges else edges | {e})   # delete / add
    for v in sorted(adj):
        N = sorted(adj[v])
        if len(N) < 2:
            continue
        j2 = 1 + max(j for o, j in nodes if o == v[0])
        v1, v2 = (v[0], j2), (v[0], j2 + 1)
        first, rest = N[0], N[1:]
        for r in range(len(rest)):                         # N[0] always in part 1
            for extra in itertools.combinations(rest, r):
                N1 = {first, *extra}
                N2 = set(N) - N1
                if strict and all(w in adj[u] for u in N1 for w in N2):
                    continue                               # no conflict triple across
                base = {e for e in edges if v not in e}
                base |= {frozenset((v1, x)) for x in N1} | {frozenset((v2, x)) for x in N2}
                yield (nodes - {v}) | {v1, v2}, frozenset(base)


class StateLimit(Exception):
    """Raised when the search exceeds its state (memory) or time budget."""


def brute_force_k(G, max_k=8, strict=False, max_states=150_000, max_seconds=60):
    """Minimum #ops to reach a cluster graph, or None if > max_k.
    Raises StateLimit if more than max_states states or max_seconds are needed.
    strict=True: a split must separate some non-adjacent u in N(v1) and
    w in N(v2) (the conflict-triple form of the split)."""
    start = (frozenset((v, 0) for v in G.nodes()),
             frozenset(frozenset(((a, 0), (b, 0))) for a, b in G.edges()))
    if _is_cluster(_adj(start)):
        return 0
    deadline = time.monotonic() + max_seconds
    seen = {_canon(start)}
    layer = [start]
    for depth in range(1, max_k + 1):
        nxt = []
        for s in layer:
            for t in _moves(s, strict):
                key = _canon(t)
                if key in seen:
                    continue
                if _is_cluster(_adj(t)):
                    return depth
                seen.add(key)
                if len(seen) > max_states or time.monotonic() > deadline:
                    raise StateLimit(f"budget exceeded at depth {depth}")
                nxt.append(t)
        layer = nxt
    return None
