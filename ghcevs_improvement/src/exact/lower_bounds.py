"""
Lower bounds for CEVS on graphs too dense for the exact solver [D35].

Model (cover form of D18/D20): pick clusters x_C to cover every vertex; an
edge in no cluster costs 2;  k = sum_C |C|(|C|+1)/2 + 2 #uncovered - n - |E|.

LP relaxation over ALL vertex sets, solved by column generation:
  master  min sum_C w(C) x_C + 2 sum_e d_e
          s.t. sum_{C ∋ v} x_C >= 1          (dual mu_v >= 0)
               d_e + sum_{C ⊇ e} x_C >= 1    (dual pi_e, 0 <= pi_e <= 2)
  pricing max_C  sum_{v∈C} mu_v + sum_{e⊆C} pi_e - w(C)      (= delta)

Two bounds valid at every iteration (not only at convergence). Lagrangian:
for any integer solution with cluster family S,
  k + n + |E| >= sum mu + sum pi - delta_ub * |S|,
and |S| <= sum_v m_v = n + #splits <= n + UB, where UB is any known solution
value (a better solution has fewer than UB operations). delta_ub is an upper
bound on the pricing optimum (the MILP's dual bound), so the bound is valid
even when pricing stops early. Farley: every column has w(C) >= 1, so its
ratio (dual weight / cost) is at most 1 + delta_ub; dividing the duals by that
makes them dual-feasible, giving LP >= (sum mu + sum pi) / (1 + delta_ub).
At convergence (delta_ub <= 0) both equal the LP value.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix


@dataclass
class LowerBound:
    lb: int                 # proven lower bound on the optimal k
    lp_value: float         # current master LP value (k scale)
    lagrangian: float       # Lagrangian bound (k scale) behind lb
    converged: bool         # pricing proved no improving column exists
    iterations: int
    columns: int
    runtime: float


def _w(C):
    s = len(C)
    return s * (s + 1) / 2


class _Master:
    def __init__(self, G, init):
        self.n = G.number_of_nodes()
        self.edges = sorted(tuple(sorted(e)) for e in G.edges())
        self.eidx = {e: i for i, e in enumerate(self.edges)}
        self.cols, self.seen = [], set()
        for v in range(self.n):
            self.add(frozenset([v]))
        for e in self.edges:
            self.add(frozenset(e))
        for C in init:
            self.add(frozenset(C))

    def add(self, C):
        if C and C not in self.seen:
            self.seen.add(C)
            self.cols.append(C)
            return True
        return False

    def solve(self):
        n, ne, nc = self.n, len(self.edges), len(self.cols)
        rows, cols = [], []
        for j, C in enumerate(self.cols):
            for v in C:
                rows.append(v); cols.append(j)
            for a, b in itertools.combinations(sorted(C), 2):
                if (a, b) in self.eidx:
                    rows.append(n + self.eidx[a, b]); cols.append(j)
        rows += [n + i for i in range(ne)]
        cols += [nc + i for i in range(ne)]
        A = coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(n + ne, nc + ne)).tocsr()
        c = np.concatenate([[_w(C) for C in self.cols], np.full(ne, 2.0)])
        res = linprog(c, A_ub=A, b_ub=-np.ones(n + ne), bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"master LP failed: {res.message}")
        duals = -res.ineqlin.marginals                 # >= 0
        return res.fun, duals[:n], duals[n:]


def _price_heuristic(G, adj, mu, pi, eidx, max_cols=60, starts=None):
    """Local-search pricing: from each start set, add or remove one vertex while
    that raises sum mu + sum pi - w(C). Returns the best distinct sets found
    (value > 0)."""
    n = len(mu)
    pe = lambda a, b: pi[eidx[(a, b) if a < b else (b, a)]]

    def gain_add(C, u):
        return mu[u] - (len(C) + 1) + sum(pe(u, x) for x in adj[u] & C)

    def gain_rem(C, u):
        return -mu[u] + len(C) - sum(pe(u, x) for x in adj[u] & C if x != u)

    found = {}
    seeds = [{v} for v in range(n)] + [set(C) for C in (starts or [])]
    for C in seeds:
        val = sum(mu[v] for v in C) - _w(C) + sum(pe(a, b) for a, b in itertools.combinations(C, 2) if b in adj[a])
        for _ in range(4 * n):
            best, bg = None, 1e-9
            for u in set().union(*(adj[x] for x in C)) - C if C else range(n):
                g = gain_add(C, u)
                if g > bg:
                    best, bg = ("+", u), g
            if len(C) > 1:
                for u in C:
                    g = gain_rem(C, u)
                    if g > bg:
                        best, bg = ("-", u), g
            if best is None:
                break
            (C.add if best[0] == "+" else C.discard)(best[1])
            val += bg
        if val > 1e-6 and len(C) >= 2:
            key = frozenset(C)
            found[key] = max(val, found.get(key, -1))
    return sorted(found, key=found.get, reverse=True)[:max_cols]


def _price_exact(n, edges, mu, pi, time_limit):
    """MILP pricing: max over vertex sets C of sum_{v in C} mu_v + sum_{e in C} pi_e - w(C),
    with w(C) = s(s+1)/2 and s = |C|. Returns (best set or None, value,
    upper bound on the optimum).

    Formulation [D37]: y_v (v in C), z_e <= y_a, z_e <= y_b (edge inside C),
    and one variable P >= w. Because w depends only on s = sum y, it is
    written exactly with the tangent lines of s(s+1)/2 at the integers:
        P >= j*s - j(j-1)/2,  j = 1..cap
    (equality holds at s = j-1 and s = j, so P = s(s+1)/2 at every integer s).
    This replaces the earlier one-variable-per-vertex-pair model, which was
    large and had a weak LP relaxation on dense graphs (D35 bound stuck near 0).

    Pruning [D35]: in an optimal C with |C| = s >= 2, removing u saves w-cost s
    and loses mu_u + (pi of u's edges inside C), so every member has
    pot(u) = mu_u + sum_{e ∋ u} pi_e >= s >= 2. Vertices with pot < 2 are
    dropped and s <= max pot. Singletons have value mu_v - 1 (checked
    directly)."""
    pot = mu.copy()
    for i, (a, b) in enumerate(edges):
        pot[a] += pi[i]; pot[b] += pi[i]
    single = int(np.argmax(mu))
    best_single = (frozenset([single]), mu[single] - 1.0)
    keep = [v for v in range(n) if pot[v] >= 2 - 1e-9]
    if len(keep) < 2:
        val = best_single[1]
        return (best_single[0] if val > 0 else None), val, max(val, 0.0)
    cap = min(len(keep), int(math.floor(max(pot[v] for v in keep) + 1e-9)))
    loc = {v: i for i, v in enumerate(keep)}
    E = [(loc[a], loc[b], i) for i, (a, b) in enumerate(edges) if a in loc and b in loc]
    k, nz = len(keep), len(E)
    Y = lambda v: v
    Z = lambda i: k + i
    PV = k + nz                                       # the penalty variable P
    nv = k + nz + 1
    c = np.zeros(nv)
    c[:k] = -mu[keep]
    c[k:k + nz] = [-pi[i] for _, _, i in E]
    c[PV] = 1.0
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for jdx, (a, b, _) in enumerate(E):               # z_e <= y_a, z_e <= y_b
        for x in (a, b):
            rows += [r, r]; cols += [Z(jdx), Y(x)]; vals += [1, -1]; lo.append(-np.inf); hi.append(0); r += 1
    for jj in range(1, cap + 1):                       # P >= jj * sum(y) - jj(jj-1)/2
        rows += [r] * (k + 1); cols += list(range(k)) + [PV]; vals += [jj] * k + [-1]
        lo.append(-np.inf); hi.append(jj * (jj - 1) / 2); r += 1
    rows += [r] * k; cols += list(range(k)); vals += [1] * k; lo.append(-np.inf); hi.append(cap); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    integrality = np.zeros(nv)
    integrality[:k] = 1                                # z and P follow from y
    ubv = np.ones(nv)
    ubv[PV] = np.inf
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nv), ubv), options={"time_limit": time_limit, "disp": False})
    dual = getattr(res, "mip_dual_bound", None)
    ub = -dual if dual is not None and np.isfinite(dual) else math.inf
    C, val = None, -math.inf
    if res.x is not None:
        members = [keep[i] for i in np.flatnonzero(np.round(res.x[:k]))]
        C = frozenset(members)
        # value recomputed from the set itself (robust to solver tolerances)
        eset = {(a, b): i for i, (a, b) in enumerate(edges)}
        val = (sum(mu[v] for v in members) - len(members) * (len(members) + 1) / 2
               + sum(pi[eset[e]] for e in itertools.combinations(sorted(members), 2) if e in eset))
        if res.status == 0:
            ub = max(val, -res.fun)
    if best_single[1] > val:
        C, val = best_single
    ub = max(ub, best_single[1], val)
    return (C if val > 1e-9 else None), val, ub


def cevs_lower_bound(G, init_clusters=(), ub=None, time_limit=300, smoothing=0.7,
                     pricing_time=None, heuristic_share=0.7, max_iters=100_000,
                     progress=None) -> LowerBound:
    """Column-generation lower bound on the optimal CEVS k.
    init_clusters: clusters of a good solution (e.g. local search) as starting
    columns. ub: value of any known solution (needed for the bound before
    convergence; defaults to |E|, the cost of deleting every edge).
    pricing_time: limit per exact pricing call (None = all remaining time).
    heuristic_share: heuristic pricing is used alone while it finds columns,
    for at most this share of time_limit; the exact MILP runs only when it
    finds none, or after that [D63]. On dense graphs one MILP call takes up to
    minutes, and calling it every iteration (D35-D37) left the LP far from
    converged, so the proven bound stayed near 0.
    progress: optional callback(iteration, proven_lb, lp_value, seconds), called
    once per iteration (k scale), for live progress output."""
    t0 = time.perf_counter()
    n, m = G.number_of_nodes(), G.number_of_edges()
    assert sorted(G.nodes()) == list(range(n))
    ub = m if ub is None else ub
    const = -n - m
    adj = [set(G[v]) for v in range(n)]
    M = _Master(G, init_clusters)
    best_lag, lp, it, converged = -math.inf, math.inf, 0, False
    center = None                                 # duals giving the best bound so far
    alpha = smoothing
    value = lambda C, mu_, pi_: (sum(mu_[v] for v in C) - _w(C)
                                 + sum(pi_[M.eidx[a, b]] for a, b in itertools.combinations(sorted(C), 2)
                                       if (a, b) in M.eidx))
    # best_lag is -inf until the first exact pricing call; report 0 until then
    report = lambda: progress is not None and progress(
        it, max(0, math.ceil(best_lag + const - 1e-6)) if math.isfinite(best_lag) else 0,
        lp + const, time.perf_counter() - t0)
    while it < max_iters:
        it += 1
        lp, mu, pi = M.solve()
        if best_lag >= lp - 1e-6:                 # bound meets the LP: done
            converged = True
            break
        elapsed = time.perf_counter() - t0
        if elapsed > time_limit:
            break
        # 1) cheap heuristic pricing at the true duals, as long as it finds columns [D63]
        if elapsed < heuristic_share * time_limit:
            added = sum(M.add(C) for C in _price_heuristic(G, adj, mu, pi, M.eidx, starts=M.cols[-200:])
                        if value(C, mu, pi) > 1e-7)
            if added:
                report()
                continue
        # 2) exact pricing. Wentges smoothing [D35]: price at a point between the
        # best-bound duals and the current ones; this damps the oscillation of
        # degenerate LPs.
        if center is None or alpha == 0:
            smu, spi = mu, pi
        else:
            smu, spi = alpha * center[0] + (1 - alpha) * mu, alpha * center[1] + (1 - alpha) * pi
        remaining = time_limit - (time.perf_counter() - t0)
        if remaining <= 0:
            break
        C, _, delta_ub = _price_exact(n, M.edges, smu, spi,
                                      remaining if pricing_time is None else min(pricing_time, remaining))
        d = max(delta_ub, 0.0)
        total = smu.sum() + spi.sum()
        lag = max(total - d * (n + ub),           # Lagrangian bound
                  total / (1.0 + d))               # Farley bound: scaled duals are feasible
        if lag > best_lag:
            best_lag, center = lag, (smu.copy(), spi.copy())
        added = M.add(C) if C is not None and value(C, mu, pi) > 1e-7 else 0
        report()
        if added == 0:
            if alpha > 0:                          # mis-pricing: next round uses the true duals
                alpha = 0.0
                continue
            if delta_ub <= 1e-7:                   # true duals, no improving column: LP optimal
                converged = True
            break
        alpha = smoothing
    if best_lag >= lp - 1e-6:                     # bound met the LP before time ran out
        converged = True
    if converged:
        best_lag = max(best_lag, lp)
    lag_k = best_lag + const
    lp_k = lp + const
    bound = lag_k
    lb = max(0, math.ceil(bound - 1e-6))
    return LowerBound(lb=lb, lp_value=lp_k, lagrangian=lag_k, converged=converged,
                      iterations=it, columns=len(M.cols), runtime=time.perf_counter() - t0)
