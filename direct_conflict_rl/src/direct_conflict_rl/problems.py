"""
Problem plug-ins of the vertex-splitting game (decision N18) and the registry.

The learner (network, DQN, training) is the same for every problem. A plug-in
only says which operations exist, what a conflict is, how a split divides the
neighbours, and how the budget rule completes a solution:

| plug-in     | target            | operations                | conflict                     | budget rule              |
|-------------|-------------------|---------------------------|------------------------------|--------------------------|
| cevs        | disjoint cliques  | add, del, split (excl.)   | induced path u-v-w           | delete non-clique parts  |
| splitonly   | disjoint cliques  | split (inclusive)         | induced path u-v-w           | greedy clique cover      |
| twoclub     | disjoint 2-clubs  | del, split (excl.)        | pair at distance exactly 3   | delete non-2-club parts  |

Split-only = Cluster Vertex Splitting (Firbas et al., DAM 2025): splits only,
INCLUSIVE (a former neighbour may stay adjacent to both copies); the cost is
the number of splits. 2-club = 2-Club Cluster Editing with Vertex Splitting
(Abu-Khzam, Isenmann, Thoumi 2024): edge deletions + exclusive splits until
every component has diameter <= 2.

Registry helpers: make_game, baseline (the published / standard heuristic),
exact (optimum on small graphs where an exact method exists).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from direct_conflict_rl.env import ConflictEnv, clique_sides
from direct_conflict_rl.game import ADD, DEL, SPLIT, Candidates, SplitGame, imm


# ================================================================ split-only
def inclusive_sides(A, v, u):
    """Inclusive split anchored at u: S1 = N(v) & N[u]; S2 = the rest of N(v),
    plus every x in S1 (x != u) that is adjacent to some vertex of the rest
    (x stays with both copies)."""
    S1, rest = clique_sides(A, v, u)
    n = A.shape[0]
    touch = imm(rest, A) > 0
    S2 = rest | (S1 & touch & (np.arange(n)[None, :] != u[:, None]))
    return S1, S2


class SplitOnlyGame(ConflictEnv):
    """Cluster Vertex Splitting: inclusive splits only; target: disjoint cliques.
    Two split rules per (v, u) (plug-in value SPLIT_VARIANTS): 0 = exclusive
    (S2 = N(v) - S1, an inclusive split with nothing shared), 1 = shared
    (neighbours on u's side that touch the other side stay with both copies).
    Rule 1 alone loses optimality on small graphs (completeness test)."""
    name = "splitonly"
    OPS = (SPLIT,)
    SPLIT_VARIANTS = (0, 1)

    def masks(self):
        A, deg, CN, X, nonadj = self._an
        none = np.zeros_like(nonadj)
        return none, none.copy(), (A == 1) & (X > 0)

    def split_sides_batch(self, v, u, var=0):
        if var == 0:
            return clique_sides(self._an[0], v, u)
        return inclusive_sides(self._an[0], v, u)

    def candidate_dconf(self, kind, a, b, S1, S2, n1, n2, e):
        """Closed form (checked against the recount in the tests; the recount was
        too slow beyond ~40 vertices). Only induced paths through v change when v
        becomes copies v1 (keeps S1) and v2 (keeps S2):
          change = P(v1) + P(v2) - |S1 & S2| - P(v)
        P(x) = paths with x at the centre or at an end; the |S1 & S2| paths
        v1-y-v2 are counted in both P(v1) and P(v2).
          centre of v1 = non-adjacent pairs inside S1
          end of v1    = sum over y in S1 of |N(y) - v - S1|, plus 1 per y in S1 & S2 (y-v2)"""
        A, deg, CN, X, nonadj = self._an
        out = np.zeros(len(kind), dtype=np.int64)
        sp = np.flatnonzero(kind == SPLIT)
        if len(sp) == 0:
            return out
        centre, endpoint = self.vertex_conflicts()
        v = a[sp]
        inter = (S1 & S2).sum(1)

        def P(S, size):
            AS = imm(S, A)                              # AS[k, y] = |N(y) & S_k|
            inside = (AS * S).sum(1) // 2               # edges inside S
            c = size * (size - 1) // 2 - inside
            end = ((deg[None, :] - 1 - AS) * S).sum(1)
            return c + end + inter

        out[sp] = P(S1, n1) + P(S2, n2) - inter - (centre[v] + endpoint[v])
        return out

    def reduce(self) -> int:
        """Safe reduction [N20]: an edge (v, x) in no triangle is a cluster {v, x}
        of its own in every solution (a bigger clique through v and x would hold a
        common neighbour). So while such an edge exists and v has another
        neighbour, split v anchored at x (rule 0: v keeps only x, the new copy the
        rest). Each costs 1 split and lowers the optimum of the remaining graph
        by exactly 1 (proof in DECISIONS.md N20), so optimal play is unchanged.
        Recorded as ordinary ("split", v, x, new) operations, counted in n_forced."""
        done = 0
        while not self.done:
            A, deg, CN, X, nonadj = self._an
            free = (A == 1) & (CN == 0) & (deg[:, None] >= 2)
            if not free.any():
                break
            v, x = (int(i) for i in np.argwhere(free)[0])
            S1, S2 = clique_sides(A, np.array([v]), np.array([x]))
            new = self.apply_split(v, S1[0], S2[0])
            self.ops.append(("split", v, x, new))
            self.n_forced += 1
            done += 1
            self._analyse()
            self.done = self.n_conflicts == 0
        return done

    def _new_copy(self, x) -> int:
        if self.n == self.A.shape[0]:
            self._grow()
        new = self.n
        self.A[new, :] = 0
        self.A[:, new] = 0
        self.origin[new] = self.origin[x]
        self.n += 1
        return new

    def finish(self):
        """Budget rule: cover every non-clique component with a greedy clique
        cover; a vertex in m cliques costs m - 1 forced splits ('fsplit')."""
        from direct_conflict_rl.reused.heuristics.clique_cover import greedy_cover
        forced = 0
        for comp in self.components():
            sub = self.A[np.ix_(comp, comp)]
            if int(sub.sum()) == len(comp) * (len(comp) - 1):
                continue
            H = nx.Graph()
            H.add_nodes_from(range(len(comp)))
            H.add_edges_from(zip(*np.nonzero(np.triu(sub, 1))))
            cover = greedy_cover(H)
            mem = {i: [] for i in range(len(comp))}
            for j, K in enumerate(cover):
                for i in K:
                    mem[i].append(j)
            for x in comp:                                   # the component's edges are all replaced
                self.A[x, :self.n] = 0
                self.A[:self.n, x] = 0
            copy_of = {}
            for i, js in mem.items():
                assert js, "a vertex with an edge is in no clique of the cover"
                copy_of[i, js[0]] = comp[i]
                for j in js[1:]:
                    new = self._new_copy(comp[i])
                    self.ops.append(("fsplit", comp[i], new))
                    forced += 1
                    copy_of[i, j] = new
            for j, K in enumerate(cover):
                ids = [copy_of[i, j] for i in K]
                for p in ids:
                    for q in ids:
                        if p != q:
                            self.A[p, q] = 1
        self.n_forced += forced
        return forced


# ==================================================================== 2-club
_FAR_DEVICE = "unset"
GPU_MIN_WORK = 2e7          # K * N^3 above which the GPU pays for the copy
FAR_CHUNK_BYTES = 5e8       # GPU memory per chunk of the distance-3 count (N22: OOM on real graphs)


def far_device():
    """Device for the batched distance-3 count: env DCRL_FAR_DEVICE (cpu / cuda /
    none; tests use cpu to check the torch path), else cuda if available, else none."""
    global _FAR_DEVICE
    if _FAR_DEVICE == "unset":
        import os
        d = os.environ.get("DCRL_FAR_DEVICE")
        if d is None:
            try:
                import torch
                d = "cuda" if torch.cuda.is_available() else "none"
            except ImportError:
                d = "none"
        _FAR_DEVICE = None if d == "none" else d
    return _FAR_DEVICE


def far_pair_counts(As):
    """[K] number of pairs at distance exactly 3 per graph. On the GPU for big
    batches (M3: 100-200 vertices), in chunks of at most FAR_CHUNK_BYTES of GPU
    memory. Exact on both paths: only zero / non-zero of walk counts (< 2**24) is used.
    Out of GPU memory (shared GPU, dense real graphs: N22): the same count on the CPU."""
    K, N = As.shape[0], As.shape[1]
    dev = far_device()
    if dev is None or K * N ** 3 < GPU_MIN_WORK:
        return far_pairs(As).sum((1, 2)) // 2
    import torch
    step = max(1, int(FAR_CHUNK_BYTES // (24 * N * N)))   # ~3 float + 3 bool [N, N] per graph
    out = np.empty(K, dtype=np.int64)
    eye = None
    for i in range(0, K, step):
        part = As[i:i + step]
        try:
            if eye is None:
                eye = torch.eye(N, dtype=torch.bool, device=dev)[None]
            A = torch.from_numpy(np.ascontiguousarray(part > 0)).to(dev).float()
            A2 = torch.bmm(A, A)
            A3 = torch.bmm(A2, A)
            far = (A3 > 0) & ~((A > 0) | (A2 > 0) | eye)
            out[i:i + step] = (far.sum((1, 2)) // 2).cpu().numpy()
            del A, A2, A3, far
        except RuntimeError as err:               # torch.cuda.OutOfMemoryError / torch.AcceleratorError
            if "out of memory" not in str(err).lower():
                raise
            A = A2 = A3 = far = None
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
            out[i:i + step] = far_pairs(part).sum((1, 2)) // 2
    return out


def far_pairs(As):
    """[K, N, N] bool: pairs at distance exactly 3."""
    with np.errstate(all="ignore"):           # numpy 2 + Apple Accelerate: false matmul warnings
        A2 = As @ As
        A3 = A2 @ As
    N = As.shape[1]
    reach = (As > 0) | (A2 > 0) | np.eye(N, dtype=bool)[None]
    return (A3 > 0) & ~reach


class TwoClubGame(SplitGame):
    """2-club cluster editing with vertex splitting: deletions + exclusive splits;
    target: every component has diameter <= 2. A conflict is a pair of vertices
    at distance exactly 3 (a component with diameter > 2 always has one).
    split_reach (plug-in value): the copy that keeps the anchor u also keeps
    the neighbours of v within this distance of u in G - v (1: the CEVS rule)."""
    name = "twoclub"
    OPS = (DEL, SPLIT)
    split_reach = 1

    def _analyse_extra(self):
        A = self._an[0]
        F3 = far_pairs(A[None].astype(np.float32))[0]
        D1 = A > 0
        D2 = (self._an[2] > 0) & ~D1 & ~np.eye(len(A), dtype=bool)     # distance exactly 2 (CN = A @ A)
        self._far = (F3, D1, D2)

    def count_conflicts(self, As):
        return far_pair_counts(As)

    def conflicts_now(self):
        return int(self._far[0].sum()) // 2

    def vertex_conflicts(self):
        F3, D1, D2 = self._far
        centre = (imm(D1, F3) * D2).sum(1)   # inner vertex next to one end
        return centre, F3.sum(1)

    def _close(self):
        """[n, n] bool: close[u, x] = x is on u's side of a split anchored at u."""
        A, deg, CN, X, nonadj = self._an
        close = (A == 1) | np.eye(self.n, dtype=bool)
        if self.split_reach >= 2:
            close |= CN >= 2              # a path u-y-x with y != v (v is one common neighbour)
        return close

    def masks(self):
        """Conflict-local, as for CEVS: delete an edge that lies on a shortest
        path of a conflict pair; split a vertex that is inside such a path."""
        A, deg, CN, X, nonadj = self._an
        n = self.n
        F3, D1, D2 = self._far
        # on[p, q] > 0: some conflict pair (x, y) has d(x, p) + 1 + d(q, y) = 3
        on = imm(F3, D2) + imm(imm(D1, F3), D1) + imm(D2, F3)
        on = (on + on.T) > 0
        edge = A == 1
        upper = np.triu(np.ones((n, n), dtype=bool), 1)
        del_mask = edge & upper & on
        inner = self.vertex_conflicts()[0] > 0
        far_side = imm(A, (~self._close()).T)       # [v, u] = |N(v) not on u's side|
        split_mask = edge & inner[:, None] & (far_side > 0)
        return np.zeros_like(edge), del_mask, split_mask

    def split_sides_batch(self, v, u, var=0):
        A = self._an[0]
        S1 = A[v].astype(bool) & self._close()[u]
        return S1, A[v].astype(bool) & ~S1

    def finish(self):
        """Budget rule: delete every edge of every component that is not a 2-club."""
        def two_club(sub):
            s = sub.astype(np.int32)
            return bool(((s + imm(s, s) + np.eye(len(s), dtype=np.int32)) > 0).all())
        return self.dissolve(two_club)


class TwoClubReach2(TwoClubGame):
    name = "twoclub_r2"
    split_reach = 2


class SplitOnlyPlain(SplitOnlyGame):
    """Split-only without the safe reduction (as in N18 / M3): ablation and tests."""
    def reduce(self):
        return 0


# ====================================================== N24: CEVS, top moves only
class CEVSTop(ConflictEnv):
    """CEVS with a short candidate list (N24): per operation type (add / delete /
    split) the TOP candidates that remove the most conflicts (ties: lower
    candidate index first). The game, its rules, costs and checks are those of
    CEVS; only the list of moves offered is shorter. The deterministic greedy
    move (most conflicts removed, first on ties) is always on the list, so the
    in-game greedy plays exactly as on the full list. A learned player chooses
    among these few moves: when to leave the greedy move is what it learns."""
    name = "cevs_top"
    TOP = 4

    def _analyse_extra(self):
        super()._analyse_extra()
        self._top = None

    def candidates(self) -> Candidates:
        if self._top is not None:
            return self._top
        c = super().candidates()
        keep = []
        for k in (ADD, DEL, SPLIT):
            idx = np.flatnonzero(c.kind == k)
            if len(idx):
                keep.append(idx[np.lexsort((idx, c.dconf[idx]))][:self.TOP])
        keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, dtype=np.int64)
        self._top = Candidates(c.kind[keep], c.a[keep], c.b[keep], c.dconf[keep], c.feat[keep], c.var[keep])
        return self._top


# ================================================================== registry
PROBLEMS = {"cevs": ConflictEnv, "splitonly": SplitOnlyGame, "twoclub": TwoClubGame,
            "twoclub_r2": TwoClubReach2, "splitonly_plain": SplitOnlyPlain, "cevs_top": CEVSTop}
BASELINE_NAME = {"cevs": "GHCEVS", "splitonly": "greedy clique cover", "twoclub": "2CCEDVS",
                 "twoclub_r2": "2CCEDVS", "splitonly_plain": "greedy clique cover", "cevs_top": "GHCEVS"}


def base_problem(problem: str) -> str:
    """The problem a plug-in variant solves (for baselines, exact methods, checks)."""
    return PROBLEMS[problem].name.split("_")[0]


def make_game(problem: str, G: nx.Graph, budget_factor: float = 1.0) -> SplitGame:
    return PROBLEMS[problem](G, budget_factor)


def baseline(problem: str, G: nx.Graph) -> int:
    """Cost of the problem's standard heuristic on G (GHCEVS / greedy clique cover / 2CCEDVS)."""
    problem = base_problem(problem)
    if problem == "cevs":
        from direct_conflict_rl.reused.heuristics.ghcevs import ghcevs
        return ghcevs(G).k
    if problem == "splitonly":
        from direct_conflict_rl.reused.heuristics.clique_cover import cover_cost, greedy_cover
        return cover_cost(G, greedy_cover(G))
    from direct_conflict_rl.reused.heuristics.twoclub import two_club_cevs
    return two_club_cevs(G).k


def exact(problem: str, G: nx.Graph, seconds: float = 60, max_candidates=None):
    """(k, proven) by the problem's exact method; (None, False) if none / not solved.
    cevs: cover ILP; splitonly: clique ILP; twoclub: none (reference = best known)."""
    problem = base_problem(problem)
    try:
        if problem == "cevs":
            from direct_conflict_rl.reused.exact.cover_ilp import solve_cover
            r = solve_cover(G, time_limit=seconds, max_candidates=max_candidates)
            return r.k, bool(r.optimal)
        if problem == "splitonly":
            from direct_conflict_rl.reused.exact.clique_ilp import solve_split_only
            return solve_split_only(G, time_limit=seconds, max_cliques=max_candidates)
    except RuntimeError:
        pass
    return None, False
