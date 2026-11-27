"""
2CCEDVS: heuristic for 2-Club Cluster Edge Deletion with Vertex Splitting.
Abu-Khzam, Isenmann, Thoumi, "Correlation Clustering with Overlap: a Heuristic
Graph Editing Approach", arXiv:2412.02704 (2024), Section 3, Algorithm 2.

Problem: turn G into a disjoint union of 2-clubs (groups whose induced
subgraph has diameter <= 2) with the fewest edge deletions + vertex splits.

Every interpretation choice is tagged [Dn] and explained in DECISIONS.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from direct_conflict_rl.reused.core import from_nx

WALK_STEPS = 8  # "the 8th power is enough to reach the stationary vector"


@dataclass
class TwoClubResult:
    k: int
    n_del: int
    n_split: int
    ops: list                 # src.core.replay format ("del", a, b) / ("split", ...)
    adj: dict                 # final graph: disjoint 2-clubs
    origin: dict              # final vertex -> original vertex
    clusters: list            # frozensets of original vertices
    runtime: float
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 2-club tests
def is_two_club(adj, X):
    """True if the subgraph induced by X has diameter <= 2 [D29]."""
    X = set(X)
    if len(X) <= 1:
        return True
    for x in X:
        near = adj[x] & X
        reach = set(near) | {x}
        for y in near:
            reach |= adj[y] & X
        if reach != X:
            return False
    return True


def is_two_club_graph(adj):
    """True if every connected component is a 2-club."""
    seen = set()
    for s in adj:
        if s in seen:
            continue
        comp, stack = set(), [s]
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack.extend(adj[x] - comp)
        seen |= comp
        if not is_two_club(adj, comp):
            return False
    return True


# ---------------------------------------------------------------- one seed
def _ball2(adj, v):
    ring1 = set(adj[v])
    ring2 = set().union(*(adj[u] for u in ring1)) - ring1 - {v} if ring1 else set()
    return ring1, ring2


def walk_probs(adj, v):
    """(nodes, p): p[i] = probability that an 8-step random walk from v ends at
    nodes[i] [D30]. Walk graph H_v: edges inside N2[v] (weight 1, both ways)
    plus, for each u at distance 2, an arc u -> v weighted by the number of
    neighbours of u outside N2[v]."""
    ring1, ring2 = _ball2(adj, v)
    nodes = [v] + sorted(ring1) + sorted(ring2)
    if len(nodes) == 1:                         # isolated vertex: the walk stays put
        return nodes, np.ones(1)
    idx = {x: i for i, x in enumerate(nodes)}
    m = len(nodes)
    W = np.zeros((m, m))
    ball = set(nodes)
    for x in nodes:
        for y in adj[x]:
            if y in ball:
                W[idx[x], idx[y]] = 1.0
    for u in ring2:
        out = len(adj[u] - ball)
        if out:
            W[idx[u], 0] += out
    P = W / W.sum(axis=1)[:, None]              # every vertex of H_v has an arc
    p = np.zeros(m)
    p[0] = 1.0
    # numpy 2.0 + Apple Accelerate emits false overflow warnings in matmul for
    # m >= 32; results are correct (checked), so silence them here only.
    with np.errstate(all="ignore"):
        for _ in range(WALK_STEPS):
            p = p @ P
    if not (np.all(np.isfinite(p)) and abs(p.sum() - 1) < 1e-9):
        raise FloatingPointError(f"random walk from {v} is not a distribution")
    return nodes, p


def walk_order(adj, v):
    """Closed 2-neighbourhood of v, most likely walk endpoints first."""
    nodes, p = walk_probs(adj, v)
    order = sorted(range(len(nodes)), key=lambda i: (-p[i], nodes[i]))  # ties: smaller id
    return [nodes[i] for i in order]


def cluster_cost(adj, X):
    """Cost of X: each member with neighbours outside X costs one operation
    (delete its single outside edge, or split it if it has several), divided by |X|."""
    X = set(X)
    return sum(1 for x in X if adj[x] - X) / len(X)


def best_prefix(adj, order):
    """Cheapest prefix of `order` that is a 2-club; ties -> larger prefix [D31].
    A singleton whose vertex has >= 2 neighbours is skipped [D32]."""
    best, best_cost = None, None
    pref = []
    for x in order:
        pref.append(x)
        if len(pref) == 1 and len(adj[x]) >= 2:
            continue
        if not is_two_club(adj, pref):
            continue
        c = cluster_cost(adj, pref)
        if best is None or c < best_cost or (c == best_cost and len(pref) > len(best)):
            best, best_cost = list(pref), c
    return best, best_cost


# ---------------------------------------------------------------- main loop
def two_club_cevs(G, max_iters=None) -> TwoClubResult:
    """Run 2CCEDVS on G (networkx graph or adjacency dict)."""
    t0 = time.perf_counter()
    adj = from_nx(G) if isinstance(G, nx.Graph) else {x: set(n) for x, n in G.items()}
    origin = {x: x for x in adj}
    next_id = max(adj, default=-1) + 1
    unassigned = set(adj)
    ops, clusters_final = [], []
    n_del = n_split = 0
    fallbacks = 0
    iters = 0
    max_iters = max_iters or 10 * (len(adj) + sum(len(a) for a in adj.values())) + 10

    while unassigned:
        iters += 1
        if iters > max_iters:
            raise RuntimeError("2CCEDVS did not terminate")
        deg = lambda x: (len(adj[x]), x)
        lo = min(unassigned, key=deg)
        hi = max(unassigned, key=lambda x: (len(adj[x]), -x))
        seeds = [lo] + ([hi] if hi != lo else [])            # [D33]
        best, best_cost = None, None
        for s in seeds:
            cand, c = best_prefix(adj, walk_order(adj, s))
            if cand is not None and (best is None or c < best_cost):
                best, best_cost = cand, c
        if best is None:                                     # [D34] fallback
            fallbacks += 1
            s = lo
            nb = sorted(adj[s], key=lambda y: (len(adj[y]), y))
            best = [s, nb[0]]

        # process(bestCluster): cut every member off from the rest of the graph
        X = set(best)
        members = []
        for x in sorted(X):
            out = adj[x] - X
            if not out:
                members.append(x)
            elif len(out) == 1:
                (y,) = out
                adj[x].discard(y); adj[y].discard(x)
                ops.append(("del", x, y))
                n_del += 1
                members.append(x)
            else:
                inside = adj[x] & X
                x_in, x_out = next_id, next_id + 1
                next_id += 2
                for y in adj.pop(x):
                    adj[y].discard(x)
                adj[x_in], adj[x_out] = set(inside), set(out)
                for y in inside:
                    adj[y].add(x_in)
                for y in out:
                    adj[y].add(x_out)
                origin[x_in] = origin[x_out] = origin.pop(x)
                ops.append(("split", x, x_in, x_out, tuple(sorted(inside)), tuple(sorted(out))))
                n_split += 1
                unassigned.discard(x)
                unassigned.add(x_out)                        # the outside copy stays in play
                X.discard(x); X.add(x_in)
                members.append(x_in)
        unassigned -= set(members)
        clusters_final.append(frozenset(origin[x] for x in members))

    return TwoClubResult(k=len(ops), n_del=n_del, n_split=n_split, ops=ops, adj=adj,
                         origin=origin, clusters=clusters_final,
                         runtime=time.perf_counter() - t0,
                         info={"fallbacks": fallbacks, "iterations": iters})
