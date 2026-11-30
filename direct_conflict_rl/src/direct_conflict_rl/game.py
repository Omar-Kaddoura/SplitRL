"""
The vertex-splitting game: the shared core of the RL framework (decision N18).

One game for every graph-modification problem whose target is a graph class
reached by edge additions, edge deletions and vertex splits. The agent starts
from the original graph; each step it picks one operation among the
candidates that touch a current CONFLICT (a small structure that the target
class forbids). Every operation costs 1 (reward -1). The episode ends when no
conflict is left, so the return is minus the cost of the solution.

What is shared (this file): the state (adjacency matrix with vertex copies,
origin of each copy, direction locks), the step, the budget rule, the
candidate list with its features, the network input, cloning and state keys.
The learner (model.py, dqn.py) only sees this interface.

What a problem plug-in defines (problems/*.py), and nothing else:
    OPS                    which operation types exist (add / del / split)
    count_conflicts(As)    number of conflicts of a batch of graphs
    vertex_conflicts()     per vertex: conflicts it is the middle of / an end of
    masks()                which operations are candidates now
    split_sides_batch()    how a split divides the neighbours (rule anchored at u)
    finish()               the budget rule: complete the solution, return its cost
Optional: a faster closed form for the change in conflicts (candidate_dconf).

Operations, as recorded in `ops` and as candidates:
    add(u, w)     ("add", u, w)
    del(u, v)     ("del", u, v)
    split(v, u)   ("split", v, u, new): v keeps the side S1 anchored at u, a new
                  copy `new` of v gets S2 (the plug-in decides S1, S2; for an
                  exclusive split they are disjoint, for an inclusive split a
                  neighbour may be on both sides)
    forced ops added by the budget rule: ("fdel", a, b), ("fsplit", v, new)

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
CHUNK = 256                    # candidates per batch in the generic recount


@dataclass
class Candidates:
    """The legal operations of one state, as parallel arrays.
    add: (a, b) = (u, w), a < b.  del: (a, b) = (u, v), a < b.
    split: a = the vertex that is split, b = the anchor neighbour."""
    kind: np.ndarray     # [K] 0 add, 1 del, 2 split
    a: np.ndarray        # [K]
    b: np.ndarray        # [K]
    dconf: np.ndarray    # [K] change in the number of conflicts
    feat: np.ndarray     # [K, N_CAND_FEATURES]
    var: np.ndarray      # [K] split variant (0 for every add / del and for one-variant problems)

    def __len__(self):
        return len(self.kind)

    def action(self, i):
        act = (KINDS[int(self.kind[i])], int(self.a[i]), int(self.b[i]))
        return act + (int(self.var[i]),) if self.var[i] else act

    def actions(self):
        return [self.action(i) for i in range(len(self))]


class SplitGame:
    """Shared core. Subclasses are the problem plug-ins."""
    name = "base"
    OPS = (ADD, DEL, SPLIT)
    SPLIT_VARIANTS = (0,)      # a plug-in may offer several split rules per (v, u)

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
        self.lock = np.zeros((self.n0, self.n0), dtype=np.int8)   # +1 added, -1 deleted
        self.budget = max(1, math.ceil(budget_factor * self.m0))
        self.ops = []
        self.t = 0                 # operations chosen by the agent
        self.n_forced = 0          # operations not chosen by the agent: safe reductions, budget rule
        self.counts = [0, 0, 0]    # adds, deletes, splits chosen by the agent
        self.truncated = False
        self._analyse()
        self.conflicts0 = self.n_conflicts
        self.done = self.n_conflicts == 0
        self.action_dconf = 0      # conflicts changed by the last agent operation itself
        if not self.done:
            self.reduce()
        self.k_start = len(self.ops)   # forced before the first move: in k, in no reward

    # ======================================================= plug-in interface
    def count_conflicts(self, As: np.ndarray) -> np.ndarray:
        """As: [K, N, N] float32 0/1 adjacency matrices -> [K] number of conflicts."""
        raise NotImplementedError

    def vertex_conflicts(self):
        """(centre, endpoint): per vertex of the current graph, the number of
        conflicts it is an inner vertex of / an end of."""
        raise NotImplementedError

    def masks(self):
        """(add, del, split) boolean [n, n] masks of the candidates. add/del:
        upper triangle (a < b); split[v, u]: split v anchored at neighbour u."""
        raise NotImplementedError

    def split_sides_batch(self, v: np.ndarray, u: np.ndarray, var: int = 0):
        """(S1, S2) boolean [len(v), n]: the neighbours each copy keeps (rule `var`)."""
        raise NotImplementedError

    def finish(self) -> int:
        """Budget rule: complete the solution with forced operations (recorded
        in self.ops), leave no conflict, return how many were added."""
        raise NotImplementedError

    def candidate_dconf(self, kind, a, b, S1, S2, n1, n2, e):
        """Change in the number of conflicts per candidate. Default: recount on
        the graph after each candidate (exact, vectorised)."""
        return self.dconf_recount(kind, a, b, S1, S2)

    def _analyse_extra(self):
        """Hook for plug-ins that cache more after each step."""

    def reduce(self) -> int:
        """Safe reductions [N20]: operations that some optimal solution of the
        current graph always contains, applied automatically after each agent
        operation (and at the start). They are recorded in self.ops, charged in
        the reward and counted in n_forced; they must keep self.done up to date.
        Returns how many were applied. Default: none (CEVS, 2-club)."""
        return 0

    # ================================================================ analysis
    def _analyse(self):
        """Counts that everything else is derived from (recomputed after each step)."""
        n = self.n
        A = self.A[:n, :n].astype(np.int32)
        deg = A.sum(1)
        CN = imm(A, A)                          # common neighbours
        X = deg[:, None] - CN - A               # X[i, j] = |N(i) - N[j]|
        nonadj = A == 0
        np.fill_diagonal(nonadj, False)
        self._an = (A, deg, CN, X, nonadj)
        self._cand = None
        self._analyse_extra()
        self.n_conflicts = self.conflicts_now()

    def conflicts_now(self) -> int:
        return int(self.count_conflicts(self._an[0][None].astype(np.float32))[0])

    def after_batch(self, kind, a, b, S1, S2, rows):
        """Adjacency matrices [len(rows), n+1, n+1] of the graphs after the
        candidates `rows` (the extra vertex n is the new copy of a split)."""
        n = self.n
        base = np.zeros((n + 1, n + 1), dtype=np.float32)
        base[:n, :n] = self._an[0]
        As = np.repeat(base[None], len(rows), 0)
        r = np.arange(len(rows))
        k, aa, bb = kind[rows], a[rows], b[rows]
        for op, val in ((ADD, 1.0), (DEL, 0.0)):
            m = k == op
            As[r[m], aa[m], bb[m]] = val
            As[r[m], bb[m], aa[m]] = val
        m = k == SPLIT
        if m.any():
            first = int(np.flatnonzero(kind == SPLIT)[0])
            s = rows[m] - first
            v = aa[m]
            s1, s2 = S1[s].astype(np.float32), S2[s].astype(np.float32)
            As[r[m], v, :n] = s1
            As[r[m], :n, v] = s1
            As[r[m], n, :n] = s2
            As[r[m], :n, n] = s2
        return As

    def dconf_recount(self, kind, a, b, S1, S2):
        K = len(kind)
        out = np.zeros(K, dtype=np.int64)
        for lo in range(0, K, CHUNK):
            rows = np.arange(lo, min(K, lo + CHUNK))
            out[rows] = self.count_conflicts(self.after_batch(kind, a, b, S1, S2, rows)).astype(np.int64)
        return out - self.n_conflicts

    def components(self):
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

    # ============================================================== candidates
    def candidates(self) -> Candidates:
        if self._cand is not None:
            return self._cand
        A, deg, CN, X, nonadj = self._an
        n, n0 = self.n, self.n0
        o = self.origin[:n]
        add_mask, del_mask, split_mask = self.masks()
        for op, mask in ((ADD, add_mask), (DEL, del_mask), (SPLIT, split_mask)):
            if op not in self.OPS or self.done:
                mask[:] = False
        au, aw = np.nonzero(add_mask)
        du, dv = np.nonzero(del_mask)
        v0, u0 = np.nonzero(split_mask)
        S1, S2 = self.split_sides_batch(v0, u0, 0)
        parts = [(v0, u0, S1, S2, np.zeros(len(v0), dtype=np.int64))]
        for var in self.SPLIT_VARIANTS[1:]:          # extra rules, only where they differ from rule 0
            T1, T2 = self.split_sides_batch(v0, u0, var)
            new = ((T1 != S1) | (T2 != S2)).any(1)
            parts.append((v0[new], u0[new], T1[new], T2[new], np.full(int(new.sum()), var, dtype=np.int64)))
        sv, su, S1, S2, svar = (np.concatenate(x) for x in zip(*parts))
        kind = np.concatenate([np.full(len(au), ADD), np.full(len(du), DEL),
                               np.full(len(sv), SPLIT)]).astype(np.int8)
        a = np.concatenate([au, du, sv]).astype(np.int64)
        b = np.concatenate([aw, dv, su]).astype(np.int64)
        var_all = np.concatenate([np.zeros(len(au) + len(du), dtype=np.int64), svar])
        n1, n2 = S1.sum(1), S2.sum(1)
        only1, only2 = S1 & ~S2, S2 & ~S1
        e = (imm(only1, A) * only2).sum(1)                     # edges between the two sides
        dconf = np.asarray(self.candidate_dconf(kind, a, b, S1, S2, n1, n2, e), dtype=np.int64)

        lock = self.lock[o[:, None], o[None, :]]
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
        ne = len(au) + len(du)
        feat[ne:, 6] = e / np.maximum(1, n1 * n2)       # split: share of cross pairs that are edges
        feat[:, 7] = copies[a] > 1
        feat[:, 8] = copies[b] > 1
        feat[:ne, 9] = np.abs(lock[a[:ne], b[:ne]])
        feat[ne:, 9] = svar                             # split: which rule (0 for one-rule problems)
        # add/delete are symmetric in (a, b), but a < b is decided by vertex ids:
        # order each pair of endpoint features (min first) so ids cannot leak [N16]
        for i, j in ((2, 3), (4, 5), (7, 8)):
            lo = np.minimum(feat[:ne, i], feat[:ne, j])
            hi = np.maximum(feat[:ne, i], feat[:ne, j])
            feat[:ne, i], feat[:ne, j] = lo, hi
        self._cand = Candidates(kind, a, b, dconf, feat, var_all)
        return self._cand

    def observe(self):
        """Network input: node features, edge list (both directions), global
        features and the candidate operations."""
        A, deg, CN, X, nonadj = self._an
        n, n0 = self.n, self.n0
        o = self.origin[:n]
        pairs = deg * (deg - 1) // 2
        centre, endpoint = self.vertex_conflicts()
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

    # ==================================================================== step
    def step(self, action):
        """action: index into candidates(), or a tuple (kind name, a, b[, split rule]).
        Returns (reward, done). Reward = -1, minus the forced operations it
        triggers: the plug-in's safe reductions [N20] and, if it ends the
        episode, the budget rule."""
        assert not self.done, "episode is over"
        before = self.n_conflicts
        c = self.candidates()
        if isinstance(action, tuple):
            k, a, b = KINDS.index(action[0]), int(action[1]), int(action[2])
            var = int(action[3]) if len(action) > 3 else 0
            if k != SPLIT and a > b:
                a, b = b, a
            hit = np.flatnonzero((c.kind == k) & (c.a == a) & (c.b == b) & (c.var == var))
            assert len(hit) == 1, f"illegal action {action}"
            i = int(hit[0])
        else:
            i = int(action)
            assert 0 <= i < len(c), f"action index {i} out of range"
        k, a, b, var = int(c.kind[i]), int(c.a[i]), int(c.b[i]), int(c.var[i])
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
            S1, S2 = self.split_sides_batch(np.array([a]), np.array([b]), var)
            new = self.apply_split(a, S1[0], S2[0])
            self.ops.append(("split", a, b, new) + ((var,) if var else ()))
        self.counts[k] += 1
        self.t += 1
        reward = -1.0
        self._analyse()
        self.action_dconf = self.n_conflicts - before
        if self.n_conflicts > 0:
            reward -= self.reduce()
        if self.n_conflicts == 0:
            self.done = True
        elif self.t >= self.budget:
            reward -= self.finish()
            self._analyse()
            assert self.n_conflicts == 0, "the budget rule left a conflict"
            self.done = self.truncated = True
        return reward, self.done

    def apply_split(self, v, S1, S2) -> int:
        """v keeps the neighbours S1, a new copy of v gets S2. Returns the new id."""
        if self.n == self.A.shape[0]:
            self._grow()
        new = self.n
        s1 = np.asarray(S1, dtype=np.uint8)
        s2 = np.asarray(S2, dtype=np.uint8)
        self.A[v, :new] = s1
        self.A[:new, v] = s1
        self.A[new, :new] = s2
        self.A[:new, new] = s2
        self.origin[new] = self.origin[v]
        self.n += 1
        return new

    def _grow(self):
        cap = self.A.shape[0]
        A = np.zeros((2 * cap, 2 * cap), dtype=np.uint8)
        A[:cap, :cap] = self.A
        origin = np.arange(2 * cap, dtype=np.int64)
        origin[:cap] = self.origin
        self.A, self.origin = A, origin

    def dissolve(self, is_ok) -> int:
        """Delete every edge of every component for which is_ok(sub-adjacency)
        is False; each deletion is recorded as 'fdel'. Returns their number."""
        forced = 0
        for comp in self.components():
            if is_ok(self.A[np.ix_(comp, comp)]):
                continue
            for i, x in enumerate(comp):
                for y in comp[i + 1:]:
                    if self.A[x, y]:
                        self.A[x, y] = self.A[y, x] = 0
                        self.ops.append(("fdel", min(x, y), max(x, y)))
                        forced += 1
        self.n_forced += forced
        return forced

    # ================================================================= results
    @property
    def k(self):
        """Cost so far: every operation, forced ones included."""
        return len(self.ops)

    def clusters(self):
        """Final clusters as sets of original vertices (one per component)."""
        assert self.done, "clusters are defined at the end of an episode"
        out = []
        for comp in self.components():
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

    # ================================================================== search
    def clone(self):
        e = self.__class__.__new__(self.__class__)
        e.__dict__.update(self.__dict__)
        e.A, e.origin, e.lock = self.A.copy(), self.origin.copy(), self.lock.copy()
        e.ops, e.counts = list(self.ops), list(self.counts)
        return e                      # cached analysis is never changed in place: shared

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


def imm(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact integer matrix product of 0/1 (or small count) matrices, as int32.
    numpy multiplies integer matrices without BLAS (about 50x slower), so this
    goes through float32, exact while every entry stays below 2**24 (counts of
    walks of length <= 3 on fewer than 4096 vertices), else through float64."""
    big = max(X.shape[-1], X.shape[-2] if X.ndim > 1 else 1) >= 4096
    dt = np.float64 if big else np.float32
    with np.errstate(all="ignore"):           # numpy 2 + Apple Accelerate: false matmul warnings
        P = X.astype(dt) @ Y.astype(dt)
    return np.rint(P).astype(np.int32)


def p3_counts(As: np.ndarray) -> np.ndarray:
    """Number of induced paths u-v-w (non-adjacent u, w with a common neighbour), per graph."""
    with np.errstate(all="ignore"):           # numpy 2 + Apple Accelerate: false matmul warnings
        CN = As @ As
    N = As.shape[1]
    nonadj = (As == 0) & ~np.eye(N, dtype=bool)[None]
    return np.rint((CN * nonadj).sum((1, 2)) / 2)


def p3_vertex_counts(A, deg, CN, nonadj):
    """(centre, endpoint) counts of induced paths u-v-w per vertex."""
    pairs = deg * (deg - 1) // 2
    centre = pairs - (CN * A).sum(1) // 2
    endpoint = (CN * nonadj).sum(1)
    return centre, endpoint
