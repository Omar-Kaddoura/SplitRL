"""
Split-only plug-in for the vertex-splitting game (Phase 3, problem 3) [D60].

Problem: Cluster Vertex Splitting (Firbas et al., SOFSEM 2024 / DAM 2025):
turn G into a cluster graph using vertex splits only. Their split is
INCLUSIVE: v is replaced by two copies and every former neighbour stays
adjacent to at least one copy (possibly both). Equivalent view: a family of
cliques of G covering every edge; one copy of v per clique containing v, so

    k = sum_v (max(m_v, 1) - 1)          (number of splits).

The game keeps the family feasible (every cluster a clique of G, every edge
covered). Moves are the CEVS move set restricted to feasible ones: add v to
a clique it is fully adjacent to (a split), remove v from a cluster if every
pair it leaves is covered elsewhere, move v between clusters, merge two
clusters whose union is a clique. ('new pair' never applies: every edge is
always covered.)
"""
from __future__ import annotations

from src.heuristics.clique_cover import cover_cost, greedy_cover, prune


class SplitOnlyState:
    """Incremental bookkeeping for one feasible clique cover (list of vertex sets)."""

    def __init__(self, G, family):
        self.n = n = G.number_of_nodes()
        self.adj = [set(G[v]) for v in range(n)]
        self.C = [[0] * n for _ in range(n)]           # shared-cluster counts
        self.cl = {}                                   # id -> set of vertices
        self.mem = [set() for _ in range(n)]           # vertex -> cluster ids
        self.next_id = 0
        self.dirty = set()                             # vertices of clusters changed since the last affected()
        for S in family:
            if len(S) >= 2:
                self._new(set(S))
        self.cost = cover_cost(G, self.family())       # also checks feasibility
        self.dirty = set()

    # -- bookkeeping --------------------------------------------------------
    def family(self):
        return [frozenset(S) for S in self.cl.values()]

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
        self.dirty |= self.cl[cid]

    def _leave(self, v, cid):
        self.dirty |= self.cl[cid]
        self.cl[cid].discard(v)
        self.mem[v].discard(cid)
        for u in self.cl[cid]:
            self.C[u][v] -= 1
            self.C[v][u] -= 1
        if len(self.cl[cid]) <= 1:                     # dissolve a 1-vertex cluster
            for u in self.cl[cid]:
                self.mem[u].discard(cid)
            del self.cl[cid]

    # -- cost changes (no state change) -------------------------------------
    def _lone(self, A, v):
        """-1 if A = {v, u} and u is elsewhere too (u loses A when v leaves)."""
        S = self.cl[A]
        if len(S) == 2:
            (u,) = S - {v}
            return -1 if len(self.mem[u]) >= 2 else 0
        return 0

    def d_add(self, v, B):
        return 1 if self.mem[v] else 0

    def d_remove(self, v, A):
        return (-1 if len(self.mem[v]) >= 2 else 0) + self._lone(A, v)

    def d_move(self, v, A, B):
        return self._lone(A, v)

    def d_merge(self, A, B):
        return -len(self.cl[A] & self.cl[B])

    def d_touch(self, A, B):
        return any(self.adj[x] & self.cl[B] for x in self.cl[A])

    # -- feasibility (no state change) ----------------------------------------
    def valid_add(self, v, B):
        return self.cl[B] <= self.adj[v]

    def valid_remove(self, v, A):
        return all(self.C[v][u] >= 2 for u in self.cl[A] if u != v)

    def valid_move(self, v, A, B):
        SB = self.cl[B]
        return SB <= self.adj[v] and all(self.C[v][u] >= 2 or u in SB for u in self.cl[A] if u != v)

    def valid_merge(self, A, B):
        SA, SB = self.cl[A], self.cl[B]
        onlyB = SB - SA
        return all(onlyB <= self.adj[x] for x in SA - SB)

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
            self.dirty |= self.cl[A] | self.cl[B]
            SB = self.cl.pop(B)
            for x in SB:                               # detach B
                self.mem[x].discard(B)
                for y in SB:
                    if y != x:
                        self.C[x][y] -= 1
            for x in SB:
                if x not in self.cl[A]:
                    self._join(x, A)
        else:
            raise ValueError(move)


def splitonly_moves(st: SplitOnlyState, v):
    """All feasible moves that involve vertex v, with their cost change."""
    out = []
    near = set()
    for u in st.adj[v]:
        near |= st.mem[u]
    own = list(st.mem[v])
    for B in near - st.mem[v]:
        if st.valid_add(v, B):
            out.append((("add", v, B), st.d_add(v, B)))
        for A in own:
            if st.valid_move(v, A, B):
                out.append((("move", v, A, B), st.d_move(v, A, B)))
    for A in own:
        if st.valid_remove(v, A):
            out.append((("remove", v, A), st.d_remove(v, A)))
        for B in near:
            if B != A and st.d_touch(A, B) and st.valid_merge(A, B):
                out.append((("merge", A, B), st.d_merge(A, B)))
    return out


def replay_inclusive(adj0, ops):
    """Apply inclusive splits ("isplit", v, v1, v2, N1, N2): N1, N2 non-empty,
    N1 | N2 = N(v) (they may overlap). Returns (adj, origin)."""
    adj = {x: set(nb) for x, nb in adj0.items()}
    origin = {x: x for x in adj}
    for op in ops:
        assert op[0] == "isplit", op
        _, v, v1, v2, N1, N2 = op
        assert v1 not in adj and v2 not in adj, op
        assert N1 and N2 and set(N1) | set(N2) == adj[v], op
        for x in adj.pop(v):
            adj[x].discard(v)
        adj[v1], adj[v2] = set(N1), set(N2)
        for x in N1:
            adj[x].add(v1)
        for x in N2:
            adj[x].add(v2)
        origin[v1] = origin[v2] = origin.pop(v)
    return adj, origin


class SplitOnlyProblem:
    """Split-only plug-in: start = greedy clique cover, cost = inclusive splits."""
    name = "splitonly"

    def start(self, G):
        return greedy_cover(G)

    def state(self, G, family):
        return SplitOnlyState(G, family)

    def moves(self, st, v):
        return splitonly_moves(st, v)

    def affected(self, st):
        """Vertices whose move list may have changed since the last call (same rule
        as the 2-club plug-in, D58): changed clusters' vertices Z, their neighbours,
        and every vertex in or next to a cluster that meets Z."""
        Z, st.dirty = st.dirty, set()
        if not Z:
            return set()
        out = set(Z)
        for z in Z:
            out |= st.adj[z]
        for S in st.cl.values():
            if not S.isdisjoint(Z):
                for x in S:
                    out.add(x)
                    out |= st.adj[x]
        return out

    def contribution(self, st, v):
        return max(len(st.mem[v]), 1) - 1

    def full_cost(self, G, family):
        return cover_cost(G, family)

    def finish(self, G, family):
        fam = prune(G, family)
        return cover_cost(G, fam), fam

    def certificate(self, G, family):
        """Inclusive splits that turn G into the family's cluster graph (one copy of v
        per clique containing v); its length is the cost. rep[x] = the cliques a
        current vertex still stands for; x ~ y iff they share a clique in rep."""
        fam = [frozenset(K) for K in family if len(K) >= 2]
        adj = {v: set(G[v]) for v in G}
        rep = {v: {i for i, K in enumerate(fam) if v in K} for v in G}
        next_id = G.number_of_nodes()
        ops = []
        for v in sorted(G):
            cur = v
            for i in sorted(rep[v])[:-1]:              # peel one copy per clique but the last
                rest = rep[cur] - {i}
                N1 = tuple(sorted(x for x in adj[cur] if i in rep[x]))
                N2 = tuple(sorted(x for x in adj[cur] if rep[x] & rest))
                op = ("isplit", cur, next_id, next_id + 1, N1, N2)
                adj, o = replay_inclusive(adj, [op])
                rep[next_id], rep[next_id + 1] = {i}, rest
                del rep[cur]
                ops.append(op)
                cur = next_id + 1
                next_id += 2
        return ops
