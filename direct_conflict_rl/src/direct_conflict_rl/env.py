"""
CEVS plug-in of the vertex-splitting game (METHODOLOGY.md, decisions N1-N11, N18).

Cluster Editing with Vertex Splitting: reach a disjoint union of cliques with
edge additions, edge deletions and exclusive vertex splits.

    conflict     induced path u-v-w (u, w not adjacent, common neighbour v)
    add(u, w)    u, w not adjacent, with a common neighbour
    del(u, v)    edge uv that lies in a conflict
    split(v, u)  v keeps N1 = N[u] & N(v); a new copy of v gets N2 = N(v) - N1
                 (exclusive), a candidate when N2 is not empty

Rules that keep every episode a valid, finite CEVS solution:
  [N6] direction lock: once a pair of original vertices had an add, no edge
       between their copies may be deleted, and the other way round.
  [N7] copies stay apart: no vertex may have two neighbours that are copies
       of the same original vertex, and two copies are never adjacent.
  [N8] budget: after `budget` steps the remaining non-clique components are
       dissolved (all their edges deleted) and those deletions are charged.

The shared core is game.py; this file only says what is CEVS-specific. The
behaviour is identical to the game before the refactor (tests/test_problems.py
compares it with a frozen copy), so M1 / M2 networks stay valid.
"""
from __future__ import annotations

import numpy as np

from direct_conflict_rl.game import (ADD, DEL, KINDS, N_CAND_FEATURES, N_GLOBAL, N_NODE_FEATURES,  # noqa: F401
                                     SPLIT, Candidates, SplitGame, imm, p3_counts, p3_vertex_counts)


def clique_sides(A, v, u):
    """Exclusive split anchored at u: S1 = N(v) & N[u], S2 = N(v) - S1."""
    n = A.shape[0]
    S1 = A[v].astype(bool) & (A[u].astype(bool) | (np.arange(n)[None, :] == u[:, None]))
    S2 = A[v].astype(bool) & ~S1
    return S1, S2


class ConflictEnv(SplitGame):
    """CEVS (add + delete + exclusive split; target: disjoint cliques)."""
    name = "cevs"
    OPS = (ADD, DEL, SPLIT)

    def count_conflicts(self, As):
        return p3_counts(As)

    def conflicts_now(self):
        A, deg, CN, X, nonadj = self._an
        return int((CN * nonadj).sum()) // 2

    def vertex_conflicts(self):
        A, deg, CN, X, nonadj = self._an
        return p3_vertex_counts(A, deg, CN, nonadj)

    def masks(self):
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
        has = (imm(A, onehot) > 0)[:, o]          # has[i, j]: i has a neighbour that is a copy of origin(j)
        add_mask = (nonadj & upper & (CN > 0) & (o[:, None] != o[None, :])
                    & (lock != -1) & ~has & ~has.T)
        # split(v, u): N(v) - N[u] is not empty, so some w there conflicts with u
        split_mask = edge & (X > 0)
        return add_mask, del_mask, split_mask

    def split_sides_batch(self, v, u, var=0):
        return clique_sides(self._an[0], v, u)

    def candidate_dconf(self, kind, a, b, S1, S2, n1, n2, e):
        """Closed form (checked against the recount in the tests):
          add:   new triples centred at u and at w, minus the ones u-x-w it closes
          del:   new triples u-x-v for common neighbours x, minus the ones through uv
          split: every non-adjacent pair across the sides is resolved; every
                 adjacent pair x in N1, y in N2 gives two new triples (v1-x-y, v2-y-x)"""
        A, deg, CN, X, nonadj = self._an
        add, dl, sp = kind == ADD, kind == DEL, kind == SPLIT
        out = np.zeros(len(kind), dtype=np.int64)
        au, aw = a[add], b[add]
        du, dv = a[dl], b[dl]
        out[add] = X[au, aw] + X[aw, au] - CN[au, aw]
        out[dl] = CN[du, dv] - X[du, dv] - X[dv, du]
        out[sp] = 3 * e - n1 * n2
        return out

    def finish(self):
        """[N8] dissolve every component that is not a clique."""
        return self.dissolve(lambda sub: int(sub.sum()) == len(sub) * (len(sub) - 1))

    def _dissolve(self):              # name used before the refactor
        forced = self.finish()
        self._analyse()
        return forced


CEVSGame = ConflictEnv
