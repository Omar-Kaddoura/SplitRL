"""FROZEN COPY of env.py before the plug-in refactor (N18), used only by tests/test_problems.py
to check that the CEVS plug-in behaves exactly as before (same candidates, features, costs).


The direct conflict-resolution game for CEVS (METHODOLOGY.md, decisions N1-N11).

The agent starts from the original graph. Each step it picks one operation
from the candidates induced by the current conflict triples:

    add(u, w)    u, w not adjacent, with a common neighbour
    del(u, v)    edge uv that lies in a conflict triple
    split(v, u)  v keeps N1 = N[u] & N(v); a new copy of v gets N2 = N(v) - N1

Every operation costs 1 (reward -1). The episode ends when no conflict triple
is left, so the return is minus the CEVS cost.

Rules that keep every episode a valid, finite CEVS solution:
  [N6] direction lock: once a pair of original vertices had an add, no edge
       between their copies may be deleted, and the other way round.
  [N7] copies stay apart: no vertex may have two neighbours that are copies
       of the same original vertex, and two copies are never adjacent.
  [N8] budget: after `budget` steps the remaining non-clique components are
       dissolved (all their edges deleted) and those deletions are charged.

Vertices are 0..n-1. A split keeps the id v for the first copy and gives the
second copy the next free id. `origin[x]` is the original vertex of x.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

ADD, DEL, SPLIT = 0, 1, 2
KINDS = ("add", "del", "split")
N_NODE_FEATURES = 6
N_CAND_FEATURES = 10
N_GLOBAL = 5


@dataclass
class Candidates:
    """The legal operations of one state, as parallel arrays.
    add: (a, b) = (u, w), a < b.  del: (a, b) = (u, v), a < b.
    split: a = the vertex that is split, b = the anchor neighbour."""
    kind: np.ndarray     # [K] 0 add, 1 del, 2 split
    a: np.ndarray        # [K]
    b: np.ndarray        # [K]
    dconf: np.ndarray    # [K] change in the number of conflict triples
    feat: np.ndarray     # [K, N_CAND_FEATURES]

    def __len__(self):
        return len(self.kind)

    def action(self, i):
        return (KINDS[int(self.kind[i])], int(self.a[i]), int(self.b[i]))

    def actions(self):
        return [self.action(i) for i in range(len(self))]


class ConflictEnv:
    def __init__(self, G: nx.Graph, budget_factor: float = 1.0):
        nodes = sorted(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        self.n0 = len(nodes)
        cap = max(2 * self.n0, 4)
        self.A = np.zeros((cap, cap), dtype=np.uint8)
        for x, y in G.edges():
            if x != y:
                self.A[idx[x], idx[y]] = self.A[idx[y], idx[x]] = 1
        self.n = self.n0
        self.m0 = int(self.A.sum()) // 2
        self.origin = np.arange(cap, dtype=np.int64)
        self.lock = np.zeros((self.n0, self.n0), dtype=np.int8)   # +1 added, -1 deleted [N6]
        self.budget = max(1, math.ceil(budget_factor * self.m0))  # [N8]
        self.ops = []
        self.t = 0                 # operations chosen by the agent
        self.n_forced = 0          # deletions charged by the budget rule
        self.counts = [0, 0, 0]    # adds, deletes, splits chosen by the agent
        self.truncated = False
        self._analyse()
        self.conflicts0 = self.n_conflicts
        self.done = self.n_conflicts == 0

    # ------------------------------------------------------------- analysis
    def _analyse(self):
        """Counts that everything else is derived from (recomputed after each step)."""
        n = self.n
        A = self.A[:n, :n].astype(np.int32)
        deg = A.sum(1)
        CN = A @ A                              # common neighbours
        X = deg[:, None] - CN - A               # X[i, j] = |N(i) - N[j]|
        nonadj = A == 0
        np.fill_diagonal(nonadj, False)
        # a conflict triple (u, v, w) = a non-adjacent pair u, w with common neighbour v
        self.n_conflicts = int((CN * nonadj).sum()) // 2
        self._an = (A, deg, CN, X, nonadj)
        self._cand = None

    def candidates(self) -> Candidates:
        if self._cand is not None:
            return self._cand
        A, deg, CN, X, nonadj = self._an
        n, n0 = self.n, self.n0
        o = self.origin[:n]
        upper = np.triu(np.ones((n, n), dtype=bool), 1)
        lock = self.lock[o[:, None], o[None, :]]
        edge = A == 1

        # del(u, v): the edge lies in a conflict triple (N[u] != N[v]) [N6]
        del_mask = edge & upper & ((X + X.T) > 0) & (lock != 1)
        # add(u, w): common neighbour, different originals [N6, N7]
        onehot = np.zeros((n, n0), dtype=np.int32)
        onehot[np.arange(n), o] = 1
        has = ((A @ onehot) > 0)[:, o]          # has[i, j]: i has a neighbour that is a copy of origin(j)
        add_mask = (nonadj & upper & (CN > 0) & (o[:, None] != o[None, :])
                    & (lock != -1) & ~has & ~has.T)
        # split(v, u): N(v) - N[u] is not empty, so some w there conflicts with u
        split_mask = edge & (X > 0)
        if self.done:
            del_mask[:] = add_mask[:] = split_mask[:] = False

        # e12[v, u] = number of edges between the two sides of split(v, u)
        e12 = np.zeros((n, n), dtype=np.int32)
        for v in np.flatnonzero(split_mask.any(1)):
            nb = np.flatnonzero(A[v])
            S = A[np.ix_(nb, nb)]
            M1 = S + np.eye(len(nb), dtype=np.int32)          # row u: indicator of N1
            e12[v, nb] = ((M1 @ S) * (1 - M1)).sum(1)

        au, aw = np.nonzero(add_mask)
        du, dv = np.nonzero(del_mask)
        sv, su = np.nonzero(split_mask)
        kind = np.concatenate([np.full(len(au), ADD), np.full(len(du), DEL),
                               np.full(len(sv), SPLIT)]).astype(np.int8)
        a = np.concatenate([au, du, sv]).astype(np.int64)
        b = np.concatenate([aw, dv, su]).astype(np.int64)
        n1, n2, e = CN[sv, su] + 1, X[sv, su], e12[sv, su]
        # Change in #conflict triples:
        #   add:   new triples centred at u and at w, minus the ones u-x-w it closes
        #   del:   new triples u-x-v for common neighbours x, minus the ones through uv
        #   split: every non-adjacent pair across the sides is resolved; every
        #          adjacent pair x in N1, y in N2 gives two new triples (v1-x-y, v2-y-x)
        dconf = np.concatenate([X[au, aw] + X[aw, au] - CN[au, aw],
                                CN[du, dv] - X[du, dv] - X[dv, du],
                                3 * e - n1 * n2]).astype(np.int64)

        copies = np.bincount(o, minlength=n0)[o]
        K = len(kind)
        feat = np.zeros((K, N_CAND_FEATURES), dtype=np.float32)
        s = float(max(1, n0))
        feat[:, 0] = dconf / s
        feat[:, 1] = CN[a, b] / s
        feat[:, 2] = X[a, b] / s
        feat[:, 3] = X[b, a] / s
        feat[:, 4] = deg[a] / s
        feat[:, 5] = deg[b] / s
        feat[len(au) + len(du):, 6] = e / np.maximum(1, n1 * n2)   # split: share of cross pairs that are edges
        feat[:, 7] = copies[a] > 1
        feat[:, 8] = copies[b] > 1
        ne = len(au) + len(du)
        feat[:ne, 9] = np.abs(lock[a[:ne], b[:ne]])
        # add/delete are symmetric in (a, b), but a < b is decided by vertex ids:
        # order each pair of endpoint features (min first) so ids cannot leak [N16]
        for i, j in ((2, 3), (4, 5), (7, 8)):
            lo = np.minimum(feat[:ne, i], feat[:ne, j])
            hi = np.maximum(feat[:ne, i], feat[:ne, j])
            feat[:ne, i], feat[:ne, j] = lo, hi
        self._cand = Candidates(kind, a, b, dconf, feat)
        return self._cand

    def observe(self):
        """Network input: node features, edge list (both directions), global
        features and the candidate operations."""
        A, deg, CN, X, nonadj = self._an
        n, n0 = self.n, self.n0
        o = self.origin[:n]
        pairs = deg * (deg - 1) // 2
        centre = pairs - (CN * A).sum(1) // 2          # conflict triples centred at v
        endpoint = (CN * nonadj).sum(1)                # conflict triples with v as an end
        copies = np.bincount(o, minlength=n0)[o]
        x = np.zeros((n, N_NODE_FEATURES), dtype=np.float32)
        s = float(max(1, n0))
        x[:, 0] = deg / s
        x[:, 1] = centre / (s * s)
        x[:, 2] = centre / np.maximum(1, pairs)
        x[:, 3] = endpoint / (s * s)
        x[:, 4] = copies > 1
        x[:, 5] = deg == 0
        glob = np.array([n / s, (int(deg.sum()) // 2) / max(1, self.m0),
                         self.n_conflicts / max(1, self.conflicts0),
                         self.t / self.budget, self.counts[SPLIT] / s], dtype=np.float32)
        return {"x": x, "edges": np.stack(np.nonzero(A)).astype(np.int64),
                "glob": glob, "cand": self.candidates()}

    # ----------------------------------------------------------------- step
    def step(self, action):
        """action: index into candidates(), or a tuple (kind name, a, b).
        Returns (reward, done). Reward = -1, minus the forced deletions if the
        budget rule ends the episode [N8]."""
        assert not self.done, "episode is over"
        c = self.candidates()
        if isinstance(action, tuple):
            k, a, b = KINDS.index(action[0]), int(action[1]), int(action[2])
            if k != SPLIT and a > b:
                a, b = b, a
            hit = np.flatnonzero((c.kind == k) & (c.a == a) & (c.b == b))
            assert len(hit) == 1, f"illegal action {action}"
            i = int(hit[0])
        else:
            i = int(action)
            assert 0 <= i < len(c), f"action index {i} out of range"
        k, a, b = int(c.kind[i]), int(c.a[i]), int(c.b[i])
        oa, ob = int(self.origin[a]), int(self.origin[b])
        if k == ADD:
            self.A[a, b] = self.A[b, a] = 1
            self.lock[oa, ob] = self.lock[ob, oa] = 1
            self.ops.append(("add", a, b))
        elif k == DEL:
            self.A[a, b] = self.A[b, a] = 0
            self.lock[oa, ob] = self.lock[ob, oa] = -1
            self.ops.append(("del", a, b))
        else:
            self._split(a, b)
        self.counts[k] += 1
        self.t += 1
        reward = -1.0
        self._analyse()
        if self.n_conflicts == 0:
            self.done = True
        elif self.t >= self.budget:
            reward -= self._dissolve()
            self.done = self.truncated = True
        return reward, self.done

    def _split(self, v, u):
        if self.n == self.A.shape[0]:
            self._grow()
        row = self.A[v, :self.n].copy()
        n1 = row & self.A[u, :self.n]
        n1[u] = 1                                   # N1 = N[u] & N(v)
        n2 = row & (1 - n1)                         # N2 = N(v) - N1
        new = self.n
        self.A[v, :new] = n1
        self.A[:new, v] = n1
        self.A[new, :new] = n2
        self.A[:new, new] = n2
        self.origin[new] = self.origin[v]
        self.n += 1
        self.ops.append(("split", v, u, new))

    def _grow(self):
        cap = self.A.shape[0]
        A = np.zeros((2 * cap, 2 * cap), dtype=np.uint8)
        A[:cap, :cap] = self.A
        origin = np.arange(2 * cap, dtype=np.int64)
        origin[:cap] = self.origin
        self.A, self.origin = A, origin

    def _components(self):
        n, A = self.n, self.A
        seen = np.zeros(n, dtype=bool)
        out = []
        for s in range(n):
            if seen[s]:
                continue
            comp, i = [s], 0
            seen[s] = True
            while i < len(comp):
                for y in np.flatnonzero(A[comp[i], :n]):
                    if not seen[y]:
                        seen[y] = True
                        comp.append(int(y))
                i += 1
            out.append(comp)
        return out

    def _dissolve(self):
        """Budget rule [N8]: delete every edge of every component that is not a
        clique. Returns the number of deletions (each is recorded as 'fdel')."""
        forced = 0
        for comp in self._components():
            sub = self.A[np.ix_(comp, comp)]
            if int(sub.sum()) == len(comp) * (len(comp) - 1):
                continue
            for i, x in enumerate(comp):
                for y in comp[i + 1:]:
                    if self.A[x, y]:
                        self.A[x, y] = self.A[y, x] = 0
                        self.ops.append(("fdel", min(x, y), max(x, y)))
                        forced += 1
        self.n_forced += forced
        self._analyse()
        assert self.n_conflicts == 0
        return forced

    # -------------------------------------------------------------- results
    @property
    def k(self):
        """Cost so far: every operation, forced deletions included."""
        return len(self.ops)

    def clusters(self):
        """Final clusters as sets of original vertices (one per component)."""
        assert self.done, "clusters are defined at the end of an episode"
        out = []
        for comp in self._components():
            C = frozenset(int(self.origin[x]) for x in comp)
            assert len(C) == len(comp), "a cluster holds two copies of one vertex"
            out.append(C)
        return out

    def summary(self):
        return {"k": self.k, "n_add": self.counts[ADD], "n_del": self.counts[DEL],
                "n_split": self.counts[SPLIT], "n_forced": self.n_forced,
                "steps": self.t, "truncated": self.truncated}

    def adjacency(self):
        """Current graph as {vertex: set(neighbours)}."""
        return {v: set(int(y) for y in np.flatnonzero(self.A[v, :self.n])) for v in range(self.n)}

    # --------------------------------------------------------------- search
    def clone(self):
        e = ConflictEnv.__new__(ConflictEnv)
        e.__dict__.update(self.__dict__)
        e.A, e.origin, e.lock = self.A.copy(), self.origin.copy(), self.lock.copy()
        e.ops, e.counts = list(self.ops), list(self.counts)
        return e                      # _an and _cand are never changed in place: shared

    def key(self):
        """Hashable description of everything that decides the future: the
        edges (copies of one original renamed by their neighbourhood) and the
        locks. Isolated vertices are left out: no operation can touch them.
        Two states with the same key are the same up to renaming copies."""
        n = self.n
        A, o = self.A[:n, :n], self.origin[:n]
        sig = {}
        for v in range(n):
            nb = np.flatnonzero(A[v])
            if len(nb):
                sig[v] = (int(o[v]), tuple(sorted(int(o[y]) for y in nb)))
        rank, count = {}, {}
        for v in sorted(sig, key=lambda v: (sig[v], v)):
            c = count.get(sig[v][0], 0)
            rank[v] = (sig[v][0], c)
            count[sig[v][0]] = c + 1
        xs, ys = np.nonzero(np.triu(A, 1))
        edges = tuple(sorted(tuple(sorted((rank[int(x)], rank[int(y)]))) for x, y in zip(xs, ys)))
        return edges, self.lock.tobytes()
