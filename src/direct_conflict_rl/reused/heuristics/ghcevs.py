"""
GHCEVS: greedy heuristic for Cluster Editing with Vertex Splitting.
Abu-Khzam, Barr, Fakhereldine, Shaw, AI4I 2021, pp. 38-41.

Every interpretation choice is tagged [Dn] and explained in DECISIONS.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx

from direct_conflict_rl.reused.core import clusters, conflict_triples, first_conflict_triple, from_nx

P_TH, F_TH = 0.75, 0.25  # values used in all of the paper's experiments


@dataclass
class Result:
    k: int                      # total operations
    n_add: int
    n_del: int
    n_split: int
    ops: list                   # see src.core.replay for the format
    adj: dict                   # final cluster graph
    origin: dict                # final vertex -> original vertex
    clusters: list              # clusters as frozensets of original vertices
    runtime: float
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- polishing
def _ratio_pair(adj, a, b):
    """|N[a] ∩ N[b]| divided by |N(a)| and by |N(b)|  [D2]."""
    inter = len(adj[a] & adj[b])
    if b in adj[a]:
        inter += 2          # a and b themselves lie in N[a] ∩ N[b]
    da, db = len(adj[a]), len(adj[b])
    return (inter / da if da else 0.0), (inter / db if db else 0.0)


def label(adj, a, b, p_th=P_TH, f_th=F_TH, prefer="forb"):
    """Polishing label of pair {a, b}: 'perm', 'forb' or None.
    Recomputed from the current graph every time [D3]; OR as printed [D2];
    if both conditions hold, `prefer` decides [D4]."""
    ra, rb = _ratio_pair(adj, a, b)
    perm = ra >= p_th or rb >= p_th
    forb = ra <= f_th or rb <= f_th
    if perm and forb:
        return prefer
    return "perm" if perm else "forb" if forb else None


def is_splitting_triple(adj, u, v, w, p_th=P_TH, f_th=F_TH, prefer="forb"):
    lab = lambda a, b: label(adj, a, b, p_th, f_th, prefer)
    return lab(u, v) == "perm" and lab(v, w) == "perm" and lab(u, w) == "forb"


# ---------------------------------------------------------------- edit costs
def cost_add(adj, a, b):
    """Ops to connect the neighbors of a with the neighbors of b [D6]:
    number of non-adjacent pairs {x, y}, x in N[a], y in N[b], x != y
    (includes the pair ab itself)."""
    Na, Nb = adj[a] | {a}, adj[b] | {b}
    missing = {frozenset((x, y)) for x in Na for y in Nb
               if x != y and y not in adj[x]}
    return len(missing)


def cost_del(adj, a, b):
    """Ops to delete ab and disconnect the common neighbors C of a and b from
    the rest of N[a] or of N[b], whichever is cheaper [D7]."""
    C = adj[a] & adj[b]
    Ra = (adj[a] | {a}) - C - {b}
    Rb = (adj[b] | {b}) - C - {a}
    ea = sum(len(adj[c] & Ra) for c in C)
    eb = sum(len(adj[c] & Rb) for c in C)
    return 1 + min(ea, eb)


# ---------------------------------------------------------------- main loop
def ghcevs(G, allow_split=True, max_splits=None, p_th=P_TH, f_th=F_TH,
           prefer="forb", respect_labels=False, rng=None, max_ops=None) -> Result:
    """Run GHCEVS on G (networkx graph or adjacency dict).

    allow_split     paper's allows_splitting flag
    max_splits      optional cap on splits (paper: splitting is switched off
                    once the allowed number is reached)
    prefer          label used when a pair is both 'perm' and 'forb' [D4]
    respect_labels  variant, off by default: never delete a 'perm' edge or
                    add a 'forb' pair unless all edits are blocked [D8]
    max_ops         safety cap (raises RuntimeError); never hit in tests
    rng             random.Random -> pick a uniformly random conflict triple
                    each step (for best-of-N); None -> first triple in
                    lexicographic order [D1]
    """
    t0 = time.perf_counter()
    adj = from_nx(G) if isinstance(G, nx.Graph) else {x: set(n) for x, n in G.items()}
    n0 = len(adj)
    origin = {x: x for x in adj}
    copies = {x: {x} for x in adj}           # original vertex -> current copies
    next_id = max(adj, default=-1) + 1
    locked_edge, locked_non = set(), set()   # pairs we added / deleted [D9]
    ops = []
    counts = {"add": 0, "del": 0, "split": 0}
    fallbacks = 0
    if max_ops is None:
        max_ops = 10 * n0 * n0 + 10

    while True:
        if rng is None:
            t = first_conflict_triple(adj)
        else:
            ts = list(conflict_triples(adj))
            t = rng.choice(ts) if ts else None
        if t is None:
            break
        if len(ops) >= max_ops:
            err = RuntimeError(f"GHCEVS exceeded max_ops={max_ops}")
            err.ops = ops
            raise err
        u, v, w = t

        can_split = allow_split and (max_splits is None or counts["split"] < max_splits)
        if can_split and is_splitting_triple(adj, u, v, w, p_th, f_th, prefer):
            next_id = _split(adj, origin, copies, ops, locked_edge, locked_non, u, v, w, next_id)
            counts["split"] += 1
            continue

        # Candidates in the paper's tie-break order: add uw, delete uv, delete vw [D5]
        cands = [("add", u, w), ("del", u, v), ("del", v, w)]
        hard_ok = [c for c in cands
                   if not _hard_blocked(adj, origin, copies, c, locked_edge, locked_non)]
        if not hard_ok and can_split:
            # every edit would undo an earlier edit -> split instead [D9]
            next_id = _split(adj, origin, copies, ops, locked_edge, locked_non, u, v, w, next_id)
            counts["split"] += 1
            fallbacks += 1
            continue
        # no allowed edit and no split: delete (never re-add) -> terminates [D9]
        pool = hard_ok or cands[1:]
        if respect_labels:
            soft_ok = [c for c in pool if not _soft_blocked(adj, c, p_th, f_th, prefer)]
            if soft_ok:
                pool = soft_ok
            else:
                fallbacks += 1
        best = min(pool, key=lambda c: (cost_add if c[0] == "add" else cost_del)(adj, c[1], c[2]))
        _, a, b = best
        key = frozenset((a, b))
        if best[0] == "add":
            adj[a].add(b); adj[b].add(a)
            locked_non.discard(key); locked_edge.add(key)
        else:
            adj[a].discard(b); adj[b].discard(a)
            locked_edge.discard(key); locked_non.add(key)
        ops.append(best)
        counts[best[0]] += 1

    return Result(k=len(ops), n_add=counts["add"], n_del=counts["del"],
                  n_split=counts["split"], ops=ops, adj=adj, origin=origin,
                  clusters=clusters(adj, origin), runtime=time.perf_counter() - t0,
                  info={"fallbacks": fallbacks})


def _hard_blocked(adj, origin, copies, c, locked_edge, locked_non):
    """An edit is hard-blocked if it undoes an earlier edit [D9], or (adds
    only) if it would put two copies of one vertex in touch [D12]."""
    kind, a, b = c
    if kind == "del":
        return frozenset((a, b)) in locked_edge
    if frozenset((a, b)) in locked_non:
        return True
    for x, y in ((a, b), (b, a)):
        for s in copies[origin[x]]:
            if s != x and (s == y or s in adj[y]):
                return True
    return False


def _soft_blocked(adj, c, p_th, f_th, prefer):
    lab = label(adj, c[1], c[2], p_th, f_th, prefer)
    return lab == ("forb" if c[0] == "add" else "perm")


def _split(adj, origin, copies, ops, locked_edge, locked_non, u, v, w, next_id):
    """Split v for conflict triple (u, v, w) [D10, D11]."""
    if len(adj[w] & adj[v]) > len(adj[u] & adj[v]):
        u, w = w, u                      # u = endpoint with more common nbrs
    N1 = (adj[u] | {u}) & adj[v]         # N[u] ∩ N(v); contains u, not w
    N2 = adj[v] - N1                     # contains w
    v1, v2 = next_id, next_id + 1
    for x in adj.pop(v):
        adj[x].discard(v)
    adj[v1], adj[v2] = set(N1), set(N2)
    for x in N1:
        adj[x].add(v1)
    for x in N2:
        adj[x].add(v2)
    o = origin[v1] = origin[v2] = origin.pop(v)
    copies[o] = (copies[o] - {v}) | {v1, v2}
    # carry edit locks over to the copies [D9]
    for key in [k for k in locked_edge if v in k]:
        locked_edge.discard(key)
        (x,) = key - {v}
        locked_edge.add(frozenset((v1 if x in N1 else v2, x)))
    for key in [k for k in locked_non if v in k]:
        locked_non.discard(key)
        (x,) = key - {v}
        locked_non.update({frozenset((v1, x)), frozenset((v2, x))})
    ops.append(("split", v, v1, v2, tuple(sorted(N1)), tuple(sorted(N2))))
    return next_id + 2

