"""
Exact CEVS via a cluster-cover ILP [D18, D20].

Rewriting the cost of a cluster family (see src/exact/ilp.py):

    k = sum_C |C|(|C|+1)/2  +  2 * #(edges in no cluster)  -  n  -  |E|

so we choose clusters x_C (binary) that cover every vertex, and pay 2 for
each edge not covered. Only clusters that can occur in an optimal solution
are enumerated [D20]:
  (a) C is connected in G (else splitting C strictly lowers k);
  (b) every v in C has |C| <= 2 deg_C(v) + 1 (else removing v from C
      strictly lowers k).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from direct_conflict_rl.reused.exact.ilp import ExactResult, _clean, cevs_cost
from direct_conflict_rl.reused.generators.base import certificate


def _popcount(x):
    return bin(x).count("1")


def candidate_clusters(G, max_nodes=20_000_000, max_candidates=None, deadline=None):
    """All vertex sets satisfying (a) and (b), singletons included.

    With slack_v(C) = 2 deg_C(v) - |C| + 1, condition (b) is slack_v >= 0
    for all v in C. It implies (a): two non-adjacent members have a common
    neighbor in C, so G[C] has diameter <= 2. Search: fix the smallest
    member s; add larger vertices in order, each within distance 2 (in G)
    of every member so far; prune when some member v cannot reach
    slack >= 0 even if all remaining neighbors of v were added.
    max_candidates: stop (RuntimeError) once more sets than this are found, to
    bound memory on dense graphs.
    deadline: time.perf_counter() value; stop (RuntimeError) once it has passed
    (checked every 10,000 search nodes), so a time limit covers the search too.
    Returns (candidates, #search nodes)."""
    n = G.number_of_nodes()
    nb = [0] * n
    for a, b in G.edges():
        nb[a] |= 1 << b
        nb[b] |= 1 << a
    d2 = []                                   # vertices within distance <= 2
    for v in range(n):
        m = nb[v] | (1 << v)
        x = nb[v]
        while x:
            low = x & -x
            m |= nb[low.bit_length() - 1]
            x ^= low
        d2.append(m)
    out, count = [], 0

    def rec(S, members, R):
        nonlocal count
        count += 1
        if count > max_nodes:
            raise RuntimeError(f"more than {max_nodes} search nodes; graph too large")
        if deadline is not None and count % 10_000 == 0 and time.perf_counter() > deadline:
            raise RuntimeError("time limit reached while listing candidate clusters")
        size = len(members)
        if all(2 * _popcount(nb[v] & S) - size + 1 >= 0 for v in members):
            out.append(frozenset(members))
            if max_candidates is not None and len(out) > max_candidates:
                raise RuntimeError(f"more than {max_candidates} candidate clusters; graph too dense")
        while R:
            low = R & -R
            w = low.bit_length() - 1
            R ^= low
            S2, m2, R2 = S | low, members + [w], R & d2[w]
            # slack_v(S2) = 2 deg_S2(v) - (size + 1) + 1; each added neighbor adds 1
            if all(2 * _popcount(nb[v] & S2) - size + _popcount(nb[v] & R2) >= 0
                   for v in m2):
                rec(S2, m2, R2)

    for s in range(n):
        higher = d2[s] & ~((1 << (s + 1)) - 1)
        rec(1 << s, [s], higher)
    return out, count


def solve_cover(G, time_limit=600, max_nodes=20_000_000, max_candidates=None) -> ExactResult:
    t0 = time.perf_counter()
    n = G.number_of_nodes()
    assert sorted(G.nodes()) == list(range(n))
    cands, _ = candidate_clusters(G, max_nodes=max_nodes, max_candidates=max_candidates,
                                  deadline=t0 + time_limit)       # the time limit covers the listing too
    edges = sorted(tuple(sorted(e)) for e in G.edges())
    eidx = {e: i for i, e in enumerate(edges)}
    nc, ne = len(cands), len(edges)

    cost = np.concatenate([[len(C) * (len(C) + 1) / 2 for C in cands], np.full(ne, 2.0)])
    const = -n - ne
    rows, cols = [], []
    for j, C in enumerate(cands):
        for v in C:                                   # rows 0..n-1: vertex covered
            rows.append(v); cols.append(j)
        Cs = sorted(C)
        for i, a in enumerate(Cs):                    # rows n..: edge covered or paid
            for b in Cs[i + 1:]:
                if (a, b) in eidx:
                    rows.append(n + eidx[a, b]); cols.append(j)
    rows += [n + i for i in range(ne)]
    cols += [nc + i for i in range(ne)]
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + ne, nc + ne)).tocsr()
    res = milp(cost, constraints=LinearConstraint(A, 1, np.inf),
               integrality=np.ones(nc + ne), bounds=Bounds(0, 1),
               options={"time_limit": max(1.0, time_limit - (time.perf_counter() - t0)), "disp": False})
    runtime = time.perf_counter() - t0
    if res.x is None:
        return ExactResult(None, False, -np.inf, None, None, None, runtime, nc, None, res.message)
    clusters = _clean([cands[j] for j in np.flatnonzero(np.round(res.x[:nc]))])  # no-op when optimal
    optimal = res.status == 0
    k_obj = int(round(res.fun + const))
    # [D38] A time-limited solution may pay 2 for an edge that is in fact covered,
    # so its objective can exceed the true cost of its clusters. Use the true
    # cost; it must match the objective exactly when the solver proves optimality.
    k = cevs_cost(G, clusters)
    assert k <= k_obj, "cluster cost above the solver objective"
    assert k == k_obj or not optimal, "optimal objective != cost formula"
    ops = certificate(G, clusters)
    assert len(ops) == k, "certificate length != cost formula"
    lb = k if optimal else (getattr(res, "mip_dual_bound", None) or -np.inf) + const
    return ExactResult(k=k, optimal=optimal, lower_bound=lb, clusters=clusters, ops=ops,
                       n_split=sum(o[0] == "split" for o in ops), runtime=runtime,
                       slots=nc, slots_used=len(clusters), status=res.message)
