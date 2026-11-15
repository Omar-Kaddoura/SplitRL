"""
2-club plug-in for the vertex-splitting game (Phase 3, checkpoint P3-M0) [D57].

Problem (Abu-Khzam, Isenmann, Thoumi 2024): turn G into a disjoint union of
2-clubs (induced diameter <= 2, D29) with the fewest edge deletions + vertex
splits; no edge additions.

Solution = a family of clusters plus an OWNER for every kept edge: each kept
edge belongs to exactly one cluster that contains both ends (after the
splits, one copy of v per cluster, and edge uv goes to the copies in its
owner). A cluster is valid if it is a 2-club using only the edges it owns.
Cost (= number of operations of the certificate):

    k = sum_v (max(m_v, 1) - 1) + #edges without an owner

Invariant kept by every move: an edge whose ends share at least one cluster
has an owner (claiming it can only shorten distances, so it never breaks a
cluster). Moves are the CEVS move set (add/split, remove, move, merge, new
pair), restricted to moves after which every cluster is still a 2-club.
"""
from __future__ import annotations

from src.core import from_nx, replay
from src.heuristics.twoclub import is_two_club_graph, two_club_cevs


def _key(a, b):
    return (a, b) if a < b else (b, a)


def _reach_all(nodes, nbr):
    """True if every node reaches all of `nodes` within 2 steps of nbr (diameter <= 2)."""
    if len(nodes) <= 1:
        return True
    need = len(nodes)
    for x in nodes:
        n1 = nbr(x)
        if not n1:
            return False
        reach = set(n1)
        reach.add(x)
        for y in n1:
            reach |= nbr(y)
        if len(reach & nodes) < need:
            return False
    return True


class TwoClubState:
    """Incremental bookkeeping for one 2-club solution. family: list of
    (vertex set, owned edges) pairs, e.g. from TwoClubProblem.start."""

    def __init__(self, G, family):
        self.n = n = G.number_of_nodes()
        self.adj = [set(G[v]) for v in range(n)]
        self.C = [[0] * n for _ in range(n)]           # shared-cluster counts
        self.cl = {}                                   # id -> set of vertices
        self.mem = [set() for _ in range(n)]           # vertex -> cluster ids
        self.own = {}                                  # id -> {vertex: owned neighbours in that cluster}
        self.owner = {}                                # edge (a < b) -> cluster id
        self.next_id = 0
        self.dirty = set()                             # vertices of clusters changed since the last affected()
        for S, E in family:
            if len(S) < 2:
                continue
            cid = self._new(S)
            for a, b in E:
                assert b in self.adj[a] and a in self.cl[cid] and b in self.cl[cid], (a, b)
                assert _key(a, b) not in self.owner, f"edge {(a, b)} has two owners"
                self._claim(a, b, cid)
        for cid, S in self.cl.items():                 # invariant: shared edges are owned
            for x in S:
                for y in self.adj[x] & S:
                    if x < y and _key(x, y) not in self.owner:
                        self._claim(x, y, cid)
        for cid, S in self.cl.items():
            assert _reach_all(S, lambda x, cid=cid: self.own[cid][x]), f"cluster {sorted(S)} is not a 2-club"
        self.cost = TwoClubProblem().full_cost(G, self.family())
        self.dirty = set()

    # -- bookkeeping --------------------------------------------------------
    def family(self):
        return [(frozenset(S), frozenset((a, b) for a in S for b in self.own[cid][a] if a < b))
                for cid, S in self.cl.items()]

    def _new(self, S):
        cid = self.next_id
        self.next_id += 1
        self.cl[cid], self.own[cid] = set(), {}
        for v in S:
            self._join(v, cid)
        return cid

    def _join(self, v, cid):
        for u in self.cl[cid]:
            self.C[u][v] += 1
            self.C[v][u] += 1
        self.cl[cid].add(v)
        self.mem[v].add(cid)
        self.own[cid].setdefault(v, set())
        self.dirty |= self.cl[cid]

    def _claim(self, a, b, cid):
        self.dirty |= self.cl[cid]
        self.owner[_key(a, b)] = cid
        self.own[cid][a].add(b)
        self.own[cid][b].add(a)

    def _claim_free(self, v, cid):
        """v's edges into cluster cid that have no owner go to cid."""
        for u in self.adj[v] & self.cl[cid]:
            if _key(u, v) not in self.owner:
                self._claim(u, v, cid)

    def _leave(self, v, cid):
        self.dirty |= self.cl[cid]
        freed = list(self.own[cid][v])
        for u in freed:
            del self.owner[_key(u, v)]
            self.own[cid][u].discard(v)
        del self.own[cid][v]
        self.cl[cid].discard(v)
        self.mem[v].discard(cid)
        for u in self.cl[cid]:
            self.C[u][v] -= 1
            self.C[v][u] -= 1
        if len(self.cl[cid]) <= 1:                     # dissolve a 1-vertex cluster
            for u in self.cl[cid]:
                self.mem[u].discard(cid)
            del self.cl[cid], self.own[cid]
        for u in freed:                                # another shared cluster takes the edge
            common = self.mem[u] & self.mem[v]
            if common:
                self._claim(u, v, min(common))

    # -- cost changes (no state change) -------------------------------------
    def d_add(self, v, B):
        d = 1 if self.mem[v] else 0
        return d - sum(1 for u in self.adj[v] & self.cl[B] if self.C[v][u] == 0)

    def d_remove(self, v, A):
        S = self.cl[A]
        d = (-1 if len(self.mem[v]) >= 2 else 0) + sum(1 for u in self.adj[v] & S if self.C[v][u] == 1)
        if len(S) == 2:                                # the other vertex loses A too
            (u,) = S - {v}
            d += -1 if len(self.mem[u]) >= 2 else 0
        return d

    def d_move(self, v, A, B):
        SA, SB = self.cl[A], self.cl[B]
        d = 0
        for u in self.adj[v] & (SA | SB):
            before = self.C[v][u]
            after = before - (u in SA) + (u in SB)
            d += (after == 0) - (before == 0)
        if len(SA) == 2:
            (u,) = SA - {v}
            d += -1 if len(self.mem[u]) >= 2 else 0
        return d

    def d_merge(self, A, B):
        SA, SB = self.cl[A], self.cl[B]
        U = SA | SB
        d = -len(SA & SB)                              # shared vertices keep one copy
        for x in U:
            for y in self.adj[x] & U:
                if y > x:
                    k = (x in SA and y in SA) + (x in SB and y in SB)
                    before = self.C[x][y]
                    after = before - k + 1
                    d += (after == 0) - (before == 0)
        return d

    def d_new(self, v, u):
        return (1 if self.mem[v] else 0) + (1 if self.mem[u] else 0) - 1

    def d_touch(self, A, B):
        return any(self.adj[x] & self.cl[B] for x in self.cl[A])

    # -- validity (no state change) ------------------------------------------
    def _add_ok(self, v, B, claimed):
        """B + v is a 2-club: v must reach every member of B within 2 steps
        (distances among B's members can only shrink)."""
        if not claimed:
            return False
        reach = set(claimed)
        for u in claimed:
            reach |= self.own[B][u]
        return self.cl[B] <= reach

    def valid_add(self, v, B):
        return self._add_ok(v, B, [u for u in self.adj[v] & self.cl[B] if self.C[v][u] == 0])

    def valid_remove(self, v, A):
        S = self.cl[A] - {v}
        own = self.own[A]
        return _reach_all(S, lambda x: own[x] - {v})

    def valid_move(self, v, A, B):
        SA = self.cl[A]
        claimed = [u for u in self.adj[v] & self.cl[B] if self.C[v][u] - (u in SA) == 0]
        return self._add_ok(v, B, claimed) and self.valid_remove(v, A)

    def valid_merge(self, A, B):
        U = self.cl[A] | self.cl[B]
        oA, oB = self.own[A], self.own[B]
        free = {}
        for x in U:
            free[x] = oA.get(x, set()) | oB.get(x, set()) | {y for y in self.adj[x] & U if self.C[x][y] == 0}
        return _reach_all(U, free.__getitem__)

    # -- apply ----------------------------------------------------------------
    def apply(self, move):
        kind = move[0]
        if kind == "add":
            _, v, B = move
            self.cost += self.d_add(v, B)
            self._join(v, B)
            self._claim_free(v, B)
        elif kind == "remove":
            _, v, A = move
            self.cost += self.d_remove(v, A)
            self._leave(v, A)
        elif kind == "move":
            _, v, A, B = move
            self.cost += self.d_move(v, A, B)
            self._leave(v, A)
            self._join(v, B)
            self._claim_free(v, B)
        elif kind == "merge":
            _, A, B = move
            self.cost += self.d_merge(A, B)
            self.dirty |= self.cl[A] | self.cl[B]
            SB, ownB = self.cl.pop(B), self.own.pop(B)
            for x in SB:                               # detach B
                self.mem[x].discard(B)
                for y in SB:
                    if y != x:
                        self.C[x][y] -= 1
            for x in SB:
                if x not in self.cl[A]:
                    self._join(x, A)
            for x, nb in ownB.items():                 # B's edges now belong to A
                for y in nb:
                    if x < y:
                        self._claim(x, y, A)
            for x in SB:
                self._claim_free(x, A)
        elif kind == "new":
            _, v, u = move
            self.cost += self.d_new(v, u)
            cid = self._new({v, u})
            self._claim(v, u, cid)
        else:
            raise ValueError(move)


def twoclub_moves(st: TwoClubState, v):
    """All valid moves that involve vertex v, with their cost change (same
    move set as the CEVS game, src.rl.env.vertex_moves)."""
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
    for u in st.adj[v]:
        if st.C[v][u] == 0:
            out.append((("new", v, u), st.d_new(v, u)))
    return out


class TwoClubProblem:
    """2-club plug-in: start = 2CCEDVS's solution, cost = deletions + splits."""
    name = "twoclub"

    def start(self, G):
        """2CCEDVS's final graph as a family: one cluster per component (with
        at least 2 vertices), owning that component's edges. Isolated copies
        are dropped (a wasted split), so the cost is <= 2CCEDVS's k."""
        res = two_club_cevs(G)
        seen, fam = set(), []
        for s in res.adj:
            if s in seen:
                continue
            comp, stack = set(), [s]
            while stack:
                x = stack.pop()
                if x not in comp:
                    comp.add(x)
                    stack.extend(res.adj[x] - comp)
            seen |= comp
            verts = frozenset(res.origin[x] for x in comp)
            assert len(verts) == len(comp), "two copies of one vertex in a component"
            if len(verts) >= 2:
                fam.append((verts, frozenset(_key(res.origin[x], res.origin[y])
                                             for x in comp for y in res.adj[x] if x < y)))
        return fam

    def state(self, G, family):
        return TwoClubState(G, family)

    def moves(self, st, v):
        return twoclub_moves(st, v)

    def affected(self, st):
        """Vertices whose move list may have changed since the last call [D58]:
        the changed clusters' vertices Z, their neighbours, and every vertex in or
        next to a cluster that meets Z (a move of w only looks at w's clusters,
        its neighbours' clusters and pair counts inside them)."""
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
        """Part of the cost that involves v: its extra copies + its deleted edges."""
        return max(len(st.mem[v]), 1) - 1 + sum(1 for u in st.adj[v] if st.C[v][u] == 0)

    def full_cost(self, G, family):
        """k of a family, computed from scratch; fails if the family is not a valid solution."""
        n = G.number_of_nodes()
        m = [0] * n
        owned = set()
        for S, E in family:
            if len(S) < 2:
                continue
            for v in S:
                m[v] += 1
            nb = {x: set() for x in S}
            for a, b in E:
                assert G.has_edge(a, b) and a in S and b in S, (a, b)
                assert (a, b) not in owned, f"edge {(a, b)} has two owners"
                owned.add((a, b))
                nb[a].add(b)
                nb[b].add(a)
            assert _reach_all(set(S), nb.__getitem__), f"cluster {sorted(S)} is not a 2-club"
        return sum(max(x, 1) - 1 for x in m) + sum(1 for a, b in G.edges() if _key(a, b) not in owned)

    def finish(self, G, family):
        fam = [(S, E) for S, E in family if len(S) >= 2]
        return self.full_cost(G, fam), fam

    def certificate(self, G, family):
        """Legal op list (deletions, then splits) whose result is the family's
        disjoint union of 2-clubs; its length is full_cost."""
        owner = {}
        clusters = [(S, E) for S, E in family if len(S) >= 2]
        for i, (_, E) in enumerate(clusters):
            for e in E:
                owner[e] = i
        adj = from_nx(G)
        ops = [("del", a, b) for a, b in sorted(map(sorted, G.edges())) if (a, b) not in owner]
        adj, origin = replay(adj, ops)
        mem = {}
        for i, (S, _) in enumerate(clusters):
            for v in S:
                mem.setdefault(v, []).append(i)
        next_id = G.number_of_nodes()
        for v in sorted(mem):
            cur = v
            for i in mem[v][:-1]:                      # peel one copy per cluster but the last
                N1 = tuple(sorted(x for x in adj[cur] if owner[_key(v, origin[x])] == i))
                N2 = tuple(sorted(set(adj[cur]) - set(N1)))
                op = ("split", cur, next_id, next_id + 1, N1, N2)
                adj, o = replay(adj, [op])                # o: new id -> id before this split
                origin = {x: origin[o[x]] for x in adj}
                ops.append(op)
                cur = next_id + 1
                next_id += 2
        assert is_two_club_graph(adj)
        return ops
