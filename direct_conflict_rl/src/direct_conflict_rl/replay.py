"""
Independent checker for episodes of the game (checkpoint M0).

It replays an operation list from the original graph with plain Python sets
and re-checks every rule without using env.py, so a bug in the environment's
array code cannot hide. Operation formats (as recorded by ConflictEnv):

    ("add", u, w)   ("del", u, v)   ("split", v, u, new)   ("fdel", a, b)
"""
from __future__ import annotations

import itertools

import networkx as nx


def start_state(G: nx.Graph):
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adj = {i: set() for i in range(len(nodes))}
    for x, y in G.edges():
        if x != y:
            adj[idx[x]].add(idx[y])
            adj[idx[y]].add(idx[x])
    return adj, {i: i for i in adj}


def has_conflict(adj):
    return any(w not in adj[u] for v in adj for u, w in itertools.combinations(adj[v], 2))


def replay(G: nx.Graph, ops, check=True):
    """Apply ops to G. With check=True every rule of the game is asserted.
    Returns (adj, origin)."""
    adj, origin = start_state(G)
    lock = {}                        # frozenset of two originals -> "add" | "del"
    forced_started = False
    for op in ops:
        kind = op[0]
        if check:
            assert not forced_started or kind == "fdel", f"agent op after forced deletions: {op}"
            assert kind == "fdel" or has_conflict(adj), f"op after the graph was solved: {op}"
        if kind == "add":
            _, u, w = op
            pair = frozenset((origin[u], origin[w]))
            if check:
                assert u != w and w not in adj[u], f"add of an edge: {op}"
                assert origin[u] != origin[w], f"add between copies: {op}"
                assert adj[u] & adj[w], f"add without a common neighbour: {op}"
                assert lock.get(pair) != "del", f"add on a deleted pair: {op}"
                assert all(origin[x] != origin[u] for x in adj[w]), f"copies would share a neighbour: {op}"
                assert all(origin[x] != origin[w] for x in adj[u]), f"copies would share a neighbour: {op}"
            adj[u].add(w)
            adj[w].add(u)
            lock[pair] = "add"
        elif kind == "del":
            _, u, v = op
            pair = frozenset((origin[u], origin[v]))
            if check:
                assert v in adj[u], f"delete of a non-edge: {op}"
                assert adj[u] | {u} != adj[v] | {v}, f"delete of an edge in no conflict: {op}"
                assert lock.get(pair) != "add", f"delete on an added pair: {op}"
            adj[u].discard(v)
            adj[v].discard(u)
            lock[pair] = "del"
        elif kind == "split":
            _, v, u, new = op
            if check:
                assert u in adj[v], f"anchor is not a neighbour: {op}"
                assert new == len(adj), f"new copy must get the next free id: {op}"
            n1 = (adj[u] | {u}) & adj[v]
            n2 = adj[v] - n1
            if check:
                assert n2, f"split with an empty side: {op}"
                assert any(w not in adj[u] for w in n2), f"split resolves no conflict: {op}"
            for x in n2:
                adj[x].discard(v)
                adj[x].add(new)
            adj[v] = n1
            adj[new] = set(n2)
            origin[new] = origin[v]
        elif kind == "fdel":
            _, a, b = op
            if check:
                assert b in adj[a], f"forced delete of a non-edge: {op}"
            adj[a].discard(b)
            adj[b].discard(a)
            forced_started = True
        else:
            raise ValueError(op)
        if check:
            _check_copies_apart(adj, origin, op)
    return adj, origin


def _check_copies_apart(adj, origin, op):
    """[N7] no vertex has two neighbours with the same original, and no vertex
    is adjacent to a copy of its own original."""
    for x, nb in adj.items():
        seen = {origin[x]}
        for y in nb:
            assert origin[y] not in seen, f"copies not apart at vertex {x} after {op}"
            seen.add(origin[y])


def final_clusters(adj, origin):
    """Clusters of a solved graph as sets of originals. Asserts that every
    component is a clique and holds no original twice."""
    seen, out = set(), []
    for s in sorted(adj):
        if s in seen:
            continue
        comp, stack = set(), [s]
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack.extend(adj[x] - comp)
        seen |= comp
        assert all(adj[x] == comp - {x} for x in comp), "a component is not a clique"
        C = frozenset(origin[x] for x in comp)
        assert len(C) == len(comp), "a cluster holds two copies of one vertex"
        out.append(C)
    return out


def clean_family(clusters):
    """Drop duplicate clusters and the single-vertex clusters of vertices that
    are also in another cluster (both only lower the cost)."""
    out = list(dict.fromkeys(C for C in clusters if C))
    count = {}
    for C in out:
        for v in C:
            count[v] = count.get(v, 0) + 1
    return [C for C in out if len(C) >= 2 or count[next(iter(C))] == 1]


def family_cost(G: nx.Graph, clusters):
    """Cheapest possible cost of ending in this cluster family (old decision D18):
    sum_v (m_v - 1) + sum_{u<v} |c_uv - e_uv|, with m_v = #clusters holding v,
    c_uv = #clusters holding both, e_uv = 1 if uv is an edge of G."""
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    edges = {frozenset((idx[x], idx[y])) for x, y in G.edges() if x != y}
    m = {i: 0 for i in range(len(nodes))}
    c = {}
    for C in clusters:
        for v in C:
            m[v] += 1
        for a, b in itertools.combinations(sorted(C), 2):
            c[frozenset((a, b))] = c.get(frozenset((a, b)), 0) + 1
    assert all(x >= 1 for x in m.values()), "a vertex is in no cluster"
    return (sum(x - 1 for x in m.values())
            + sum(1 for e in edges if e not in c)
            + sum(cnt - (e in edges) for e, cnt in c.items()))


def verify_episode(G: nx.Graph, env):
    """All end-of-episode checks. Returns the cleaned cluster family."""
    assert env.done
    adj, origin = replay(G, env.ops, check=True)
    assert adj == env.adjacency(), "replay does not reproduce the final graph"
    assert all(origin[x] == int(env.origin[x]) for x in adj), "origins differ"
    clusters = final_clusters(adj, origin)
    assert sorted(map(sorted, clusters)) == sorted(map(sorted, env.clusters()))
    s = env.summary()
    assert s["k"] == len(env.ops) == s["n_add"] + s["n_del"] + s["n_split"] + s["n_forced"]
    assert s["steps"] == s["n_add"] + s["n_del"] + s["n_split"] <= env.budget
    assert s["truncated"] == (s["n_forced"] > 0)
    family = clean_family(clusters)
    assert s["k"] >= family_cost(G, family), "cost below the lower bound of its own clusters"
    return family
