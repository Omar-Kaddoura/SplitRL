"""
Local search for CEVS over cluster families [D24].

A solution is a family of clusters (vertex v in m_v of them). Its cost is
the exact CEVS k of D18:

    k = sum_v (max(m_v, 1) - 1) + sum_{u<v} |c_uv - e_uv|

(a vertex in no cluster counts as a singleton cluster). Moves, each with an
O(cluster size) cost change:
  add(v, B)      v joins cluster B (one more copy of v = a split)
  remove(v, A)   v leaves A (if A shrinks to one vertex, A is dissolved)
  move(v, A, B)  v leaves A and joins B
  merge(A, B)    A and B become one cluster
Iterated local search: best-improvement descent per vertex, then a random
perturbation; keep the best family seen. Result -> legal op list via
src.generators.base.certificate.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

from src.exact.ilp import cevs_cost
from src.generators.base import certificate


class ClusterState:
    def __init__(self, G, clusters):
        self.n = n = G.number_of_nodes()
        self.adj = [set(G[v]) for v in range(n)]
        self.C = [[0] * n for _ in range(n)]           # shared-cluster counts
        self.cl = {}                                   # id -> set of vertices
        self.mem = [set() for _ in range(n)]           # vertex -> cluster ids
        self.next_id = 0
        for S in clusters:
            if len(S) >= 2:
                self._new(set(S))
        self.cost = cevs_cost(G, self.family())

    # -- bookkeeping --------------------------------------------------------
    def family(self):
        fam = [frozenset(S) for S in self.cl.values()]
        covered = set().union(*fam) if fam else set()
        return fam + [frozenset([v]) for v in range(self.n) if v not in covered]

    def _new(self, S):
        cid = self.next_id
        self.next_id += 1
        self.cl[cid] = set()
        for v in S:
            self._join(v, cid)
        return cid

    def _join(self, v, cid):
        for u in self.cl[cid]:
            self.C[u][v] += 1
            self.C[v][u] += 1
        self.cl[cid].add(v)
        self.mem[v].add(cid)

    def _leave(self, v, cid):
        self.cl[cid].discard(v)
        self.mem[v].discard(cid)
        for u in self.cl[cid]:
            self.C[u][v] -= 1
            self.C[v][u] -= 1
        if len(self.cl[cid]) == 1:                     # dissolve a 1-vertex cluster
            (u,) = self.cl[cid]
            self.mem[u].discard(cid)
            del self.cl[cid]
        elif not self.cl[cid]:
            del self.cl[cid]

    # -- cost changes (no state change) -------------------------------------
    def _pair_add(self, v, u):                         # c_uv -> c_uv + 1
        return -1 if (u in self.adj[v] and self.C[v][u] == 0) else 1

    def _pair_remove(self, v, u):                      # c_uv -> c_uv - 1
        return 1 if (u in self.adj[v] and self.C[v][u] == 1) else -1

    def d_add(self, v, B):
        S = self.cl[B]
        return (1 if self.mem[v] else 0) + sum(self._pair_add(v, u) for u in S)

    def d_remove(self, v, A):
        S = self.cl[A]
        d = (-1 if len(self.mem[v]) >= 2 else 0) + sum(self._pair_remove(v, u) for u in S if u != v)
        if len(S) == 2:                                # the other vertex loses A too
            (u,) = S - {v}
            d += -1 if len(self.mem[u]) >= 2 else 0
        return d

    def d_move(self, v, A, B):
        SA, SB = self.cl[A], self.cl[B]
        d = sum(self._pair_remove(v, u) for u in SA - SB if u != v)
        d += sum(self._pair_add(v, u) for u in SB - SA)
        if len(SA) == 2:
            (u,) = SA - {v}
            d += -1 if len(self.mem[u]) >= 2 else 0
        return d

    def d_merge(self, A, B):
        SA, SB = self.cl[A], self.cl[B]
        both = SA & SB
        d = -len(both)                                 # shared vertices keep one copy
        for x in SA - SB:                              # new pairs across the two sides
            for y in SB - SA:
                d += self._pair_add(x, y)
        for x in both:                                 # pairs counted twice before
            for y in (SA | SB):
                if y != x and (y not in both or y > x):
                    k = (y in SA) + (y in SB)          # clusters that held {x, y}
                    if k == 2:
                        c, e = self.C[x][y], y in self.adj[x]
                        d += abs(c - 1 - e) - abs(c - e)
        return d

    # -- apply ----------------------------------------------------------------
    def apply(self, move):
        kind = move[0]
        if kind == "add":
            _, v, B = move
            self.cost += self.d_add(v, B)
            self._join(v, B)
        elif kind == "remove":
            _, v, A = move
            self.cost += self.d_remove(v, A)
            self._leave(v, A)
        elif kind == "move":
            _, v, A, B = move
            self.cost += self.d_move(v, A, B)
            self._leave(v, A)
            self._join(v, B)
        elif kind == "merge":
            _, A, B = move
            self.cost += self.d_merge(A, B)
            SB = self.cl.pop(B)
            for x in SB:                               # detach B without dissolving A
                self.mem[x].discard(B)
                for y in SB:
                    if y != x:
                        self.C[x][y] -= 1
            for x in SB:
                if x not in self.cl[A]:
                    self._join(x, A)
        elif kind == "new":                            # v and u form a new pair cluster
            _, v, u = move
            self.cost += (1 if self.mem[v] else 0) + (1 if self.mem[u] else 0) + \
                (-1 if (u in self.adj[v] and self.C[v][u] == 0) else 1)
            self._new({v, u})

    # -- neighbourhood ----------------------------------------------------------
    def best_move_for(self, v):
        """Best improving move that involves vertex v, or None."""
        best, bd = None, 0
        near = set()
        for u in self.adj[v]:
            near |= self.mem[u]
        own = list(self.mem[v])
        for B in near - self.mem[v]:
            d = self.d_add(v, B)
            if d < bd:
                best, bd = ("add", v, B), d
            for A in own:
                if B in self.cl and A in self.cl:
                    d = self.d_move(v, A, B)
                    if d < bd:
                        best, bd = ("move", v, A, B), d
        for A in own:
            d = self.d_remove(v, A)
            if d < bd:
                best, bd = ("remove", v, A), d
            for B in near:
                if B != A and self.d_touch(A, B):
                    d = self.d_merge(A, B)
                    if d < bd:
                        best, bd = ("merge", A, B), d
        for u in self.adj[v]:                          # isolated edge -> pair cluster
            if self.C[v][u] == 0:
                d = (1 if self.mem[v] else 0) + (1 if self.mem[u] else 0) - 1
                if d < bd:
                    best, bd = ("new", v, u), d
        return best

    def d_touch(self, A, B):
        return any(self.adj[x] & self.cl[B] for x in self.cl[A])


@dataclass
class LSResult:
    k: int
    clusters: list
    ops: list
    n_split: int
    runtime: float
    iterations: int
    start_k: int
    checkpoints: dict = None    # seconds -> best k found by then


def descend(state, rng, deadline):
    """Best-improvement per vertex until no vertex has an improving move."""
    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False
        order = list(range(state.n))
        rng.shuffle(order)
        for v in order:
            m = state.best_move_for(v)
            if m is not None:
                state.apply(m)
                improved = True


def perturb(state, rng, strength):
    """Kick `strength` random vertices: drop all their clusters, or join a
    random cluster of a neighbour."""
    for v in rng.sample(range(state.n), min(strength, state.n)):
        if state.mem[v] and rng.random() < 0.5:
            for A in list(state.mem[v]):
                if A in state.cl:
                    state.apply(("remove", v, A))
        else:
            near = set()
            for u in state.adj[v]:
                near |= state.mem[u]
            near -= state.mem[v]
            if near:
                state.apply(("add", v, rng.choice(sorted(near))))


def local_search(G, start_clusters, time_budget=1.0, max_iters=None, seed=0, strength=3,
                 checkpoints=()):
    """Iterated local search from a start family (e.g. GHCEVS's clusters).
    Stops after time_budget seconds or max_iters perturbation rounds.
    checkpoints: times (s) at which to record the best k so far, so one run
    gives e.g. the 10 s and 60 s results."""
    t0 = time.perf_counter()
    marks = sorted(t for t in checkpoints if t <= time_budget)
    seen = {}
    deadline = t0 + time_budget
    rng = random.Random(seed)
    state = ClusterState(G, start_clusters)
    start_k = state.cost
    descend(state, rng, deadline)
    best_k, best_fam = state.cost, state.family()
    it = 0
    while time.perf_counter() < deadline and (max_iters is None or it < max_iters):
        it += 1
        perturb(state, rng, strength)
        descend(state, rng, deadline)
        if state.cost <= best_k:
            if state.cost < best_k:
                best_k, best_fam = state.cost, state.family()
        else:
            state = ClusterState(G, best_fam)         # restart from the best
        while marks and time.perf_counter() - t0 >= marks[0]:
            seen[marks.pop(0)] = best_k
    for t in marks:                                   # budget ended before these marks
        seen[t] = best_k
    assert cevs_cost(G, best_fam) == best_k, "incremental cost drifted"
    ops = certificate(G, best_fam)
    return LSResult(k=best_k, clusters=best_fam, ops=ops,
                    n_split=sum(o[0] == "split" for o in ops),
                    runtime=time.perf_counter() - t0, iterations=it, start_k=start_k,
                    checkpoints=seen)
