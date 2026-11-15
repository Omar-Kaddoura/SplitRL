"""
RL environment for vertex splitting (Phase 2, checkpoint M0) [D40].

Improvement game in the style of ECO-DQN (Barrett et al., AAAI 2020): the
agent starts from a complete solution and, each step, picks ONE VERTEX; a
fixed rule then applies the best move for that vertex (Version A), even if
it makes the solution worse, so the agent can climb out of local optima.
Moves are reversible. Reward = improvement over the best score seen so far.

Version B (mode="vertex_move", D46): the agent picks a vertex AND a move type
(add/split, move, remove, merge, new pair); the rule then applies the best
move of that type for that vertex. Action index = v * 5 + type.

The game knows only vertices, clusters and moves. The cost of a move comes
from a problem plug-in; CEVS is the first plug-in (`CEVSProblem`), built on
the incremental cost bookkeeping of src/heuristics/local_search.ClusterState
(checked against a full recount in tests/test_baselines.py). The 2-club
plug-in (`problem="twoclub"`, D57) lives in src/rl/twoclub.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.exact.ilp import _clean, cevs_cost
from src.generators.base import certificate
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import ClusterState

N_FEATURES = 8                                          # Version A
KINDS_B = ("add", "move", "remove", "merge", "new")      # Version B move types
KIND_INDEX = {k: i for i, k in enumerate(KINDS_B)}
N_FEATURES_B = 10
MODES = {"vertex": (N_FEATURES, 1), "vertex_move": (N_FEATURES_B, len(KINDS_B))}   # (features, move types)


# ---------------------------------------------------------------- plug-ins
class GameClusterState(ClusterState):
    """ClusterState plus a running count of wrong pairs per vertex, wrong[v] =
    sum_u |c_uv - e_uv|, so the 'cost share' feature is O(1) per vertex instead of
    O(n) (D66; identical values, checked in tests/test_env.py). Local search keeps
    the plain ClusterState."""

    def __init__(self, G, clusters):
        self.wrong = [G.degree(v) for v in range(G.number_of_nodes())]   # c = 0: every edge is a wrong pair
        super().__init__(G, clusters)

    def _bump(self, x, y, d):
        e = y in self.adj[x]
        before = abs(self.C[x][y] - e)
        self.C[x][y] += d
        self.C[y][x] += d
        diff = abs(self.C[x][y] - e) - before
        self.wrong[x] += diff
        self.wrong[y] += diff

    def _join(self, v, cid):
        for u in self.cl[cid]:
            self._bump(u, v, 1)
        self.cl[cid].add(v)
        self.mem[v].add(cid)

    def _leave(self, v, cid):
        self.cl[cid].discard(v)
        self.mem[v].discard(cid)
        for u in self.cl[cid]:
            self._bump(u, v, -1)
        if len(self.cl[cid]) == 1:                     # dissolve a 1-vertex cluster (as ClusterState)
            (u,) = self.cl[cid]
            self.mem[u].discard(cid)
            del self.cl[cid]
        elif not self.cl[cid]:
            del self.cl[cid]

    def apply(self, move):
        if move[0] != "merge":
            return super().apply(move)                 # add / remove / move / new use _join and _leave
        _, A, B = move                                 # as ClusterState, with _bump for the counts
        self.cost += self.d_merge(A, B)
        SB = self.cl.pop(B)
        SBl = sorted(SB)
        for x in SB:
            self.mem[x].discard(B)
        for i, x in enumerate(SBl):
            for y in SBl[i + 1:]:
                self._bump(x, y, -1)
        for x in SB:
            if x not in self.cl[A]:
                self._join(x, A)


class CEVSProblem:
    """CEVS plug-in: cost k = sum_v (max(m_v,1) - 1) + sum_{u<v} |c_uv - e_uv|."""
    name = "cevs"

    def start(self, G):
        """Starting cluster family: GHCEVS's clusters."""
        return ghcevs(G).clusters

    def state(self, G, clusters):
        return GameClusterState(G, clusters)

    def full_cost(self, G, family):
        return cevs_cost(G, family)

    def certificate(self, G, family):
        """Legal operation list that produces this family (for checking/reporting)."""
        return certificate(G, family)

    def moves(self, st, v):
        return vertex_moves(st, v)

    def contribution(self, st, v):
        """Part of the cost that involves v: its extra copies + its wrong pairs."""
        return max(len(st.mem[v]), 1) - 1 + st.wrong[v]

    def finish(self, G, family):
        """(k, family) of a cleaned family [D40]."""
        fam = _clean(family)
        return cevs_cost(G, fam), fam


def get_problem(problem):
    """A plug-in instance from its name ('cevs', 'twoclub', 'splitonly') or the instance itself."""
    if not isinstance(problem, str):
        return problem
    if problem == "twoclub":
        from src.rl.twoclub import TwoClubProblem   # D57
        return TwoClubProblem()
    if problem == "splitonly":
        from src.rl.splitonly import SplitOnlyProblem   # D60
        return SplitOnlyProblem()
    return PROBLEMS[problem]()


PROBLEMS = {"cevs": CEVSProblem}


# ---------------------------------------------------------------- moves of one vertex
def vertex_moves(st: ClusterState, v):
    """All moves that involve vertex v, with their cost change (negative = better).
    Same move set as local search: add v to a nearby cluster (a split if v is
    already in one), remove v from a cluster, move v between clusters, merge
    one of v's clusters with a touching cluster, or pair v with an uncovered
    neighbour."""
    out = []
    near = set()
    for u in st.adj[v]:
        near |= st.mem[u]
    own = list(st.mem[v])
    for B in near - st.mem[v]:
        out.append((("add", v, B), st.d_add(v, B)))
        for A in own:
            out.append((("move", v, A, B), st.d_move(v, A, B)))
    for A in own:
        out.append((("remove", v, A), st.d_remove(v, A)))
        for B in near:
            if B != A and st.d_touch(A, B):
                out.append((("merge", A, B), st.d_merge(A, B)))
    for u in st.adj[v]:
        if st.C[v][u] == 0:
            d = (1 if st.mem[v] else 0) + (1 if st.mem[u] else 0) - 1
            out.append((("new", v, u), d))
    return out


# ---------------------------------------------------------------- environment
@dataclass
class StepResult:
    obs: dict
    reward: float
    done: bool
    info: dict


class SplitEnv:
    """One graph, one episode.

    obs = {"x": float32 [n, N_FEATURES] vertex features,
           "edges": int64 [2, E] original edges (both directions),
           "same": int64 [2, S] same-cluster links (both directions),
           "mask": bool [n] vertices that have at least one move
                   (Version B: bool [n * 5], vertex v has a move of type k at v * 5 + k),
           "glob": float32 [3] global features}
    Vertex features (all scaled to about [-1, 1]):
      0 degree / max degree           4 best 'move' gain
      1 #clusters containing v / 4    5 best 'remove' gain
      2 best gain of any move         6 cost contribution of v / (1 + degree)
      3 best 'add/split' gain         7 steps since v was last chosen / T
    Gains are -(cost change) / (1 + degree), clipped to [-5, 5]: positive =
    improvement. Feature 6 is clipped to [0, 5].
    Global: (cost - best)/n, steps left / T, best / initial cost.
    Version B features: 0 degree, 1 #clusters, 2 best gain of any move,
      3-7 best gain of each move type (add, move, remove, merge, new),
      8 cost contribution, 9 steps since last chosen.
    """

    def __init__(self, G, problem="cevs", episode_factor=2.0, start_clusters=None, seed=0, mode="vertex"):
        self.G = G
        self.mode = mode
        self.n_features, self.K = MODES[mode]
        self.n = G.number_of_nodes()
        assert sorted(G.nodes()) == list(range(self.n))
        self.problem = get_problem(problem)
        self.T = max(1, int(round(episode_factor * self.n)))
        self.start_clusters = start_clusters
        self.deg = np.array([G.degree(v) for v in range(self.n)], dtype=np.float32)
        self.maxdeg = max(1.0, float(self.deg.max())) if self.n else 1.0
        e = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
        self.edges = np.concatenate([e.T, e[:, ::-1].T], axis=1) if len(e) else np.zeros((2, 0), np.int64)
        self.rng = np.random.default_rng(seed)

    # -- episode control ----------------------------------------------------
    def reset(self):
        start = self.start_clusters if self.start_clusters is not None else self.problem.start(self.G)
        self.st = self.problem.state(self.G, start)
        self.t = 0
        self.initial = self.st.cost
        self.best = self.st.cost
        self.best_family = self.st.family()
        self.last_chosen = np.full(self.n, -self.T, dtype=np.int64)
        self._moves_cache = None
        if hasattr(self.problem, "affected"):
            self.problem.affected(self.st)                  # start with a clean change list
        return self._obs()

    def step(self, a):
        """Version A: a = vertex; apply its best move, even if it is uphill.
        Version B: a = v * 5 + type; apply v's best move of that type."""
        v, k = divmod(int(a), self.K)
        moves = self._moves()[v]
        if self.K > 1:
            moves = [md for md in moves if md[0][0] == KINDS_B[k]]
        info = {"vertex": v, "kind": None, "move": None, "delta": 0}
        if moves:
            move, delta = min(moves, key=lambda md: (md[1], str(md[0])))
            self.st.apply(move)
            info.update(kind=move[0], move=move, delta=delta)
        self.last_chosen[v] = self.t
        self.t += 1
        if hasattr(self.problem, "affected") and self._moves_cache is not None:
            for w in self.problem.affected(self.st):       # only moves that may have changed [D58]
                self._moves_cache[w] = self.problem.moves(self.st, w)
        else:
            self._moves_cache = None
        reward = 0.0
        if self.st.cost < self.best:
            reward = (self.best - self.st.cost) / max(1, self.n)
            self.best = self.st.cost
            self.best_family = self.st.family()
        done = self.t >= self.T
        info.update(cost=self.st.cost, best=self.best)
        return StepResult(self._obs(), reward, done, info)

    # -- helpers ------------------------------------------------------------
    def _moves(self):
        if self._moves_cache is None:
            self._moves_cache = [self.problem.moves(self.st, v) for v in range(self.n)]
        return self._moves_cache

    def contribution(self, v):
        """Part of the cost that involves v (from the plug-in)."""
        return self.problem.contribution(self.st, v)

    def _obs(self):
        n, st = self.n, self.st
        x = np.zeros((n, self.n_features), dtype=np.float32)
        mask = np.zeros((n, self.K), dtype=bool)
        moves = self._moves()
        for v in range(n):
            scale = 1.0 + self.deg[v]
            best = [None] * len(KINDS_B)                       # best gain per move type
            for mv, d in moves[v]:
                k = KIND_INDEX[mv[0]]
                g = float(np.clip(-d / scale, -5.0, 5.0))
                best[k] = g if best[k] is None else max(best[k], g)
            anyg = max([b for b in best if b is not None], default=0.0)
            head = [self.deg[v] / self.maxdeg, len(st.mem[v]) / 4.0, anyg]
            tail = [min(5.0, self.contribution(v) / scale),
                    min(1.0, (self.t - self.last_chosen[v]) / self.T)]
            if self.K == 1:                                    # Version A: 'new pair' counts as add
                add = max([b for b in (best[0], best[4]) if b is not None], default=0.0)
                x[v] = head + [add, best[1] or 0.0, best[2] or 0.0] + tail
                mask[v, 0] = bool(moves[v])
            else:
                x[v] = head + [b or 0.0 for b in best] + tail
                mask[v] = [b is not None for b in best]
        same = [(a, b) for S in st.cl.values() for a in S for b in S if a != b]
        same = np.array(same, dtype=np.int64).T if same else np.zeros((2, 0), np.int64)
        glob = np.array([(st.cost - self.best) / max(1, n), (self.T - self.t) / self.T,
                         self.best / max(1, self.initial)], dtype=np.float32)
        return {"x": x, "edges": self.edges, "same": same, "mask": mask.reshape(-1), "glob": glob}

    # -- results --------------------------------------------------------------
    def result(self):
        """Best solution of the episode, cleaned [D40]: duplicate clusters and
        redundant single-vertex clusters are removed (this can only lower the
        cost), then scored with the full formula and turned into a legal op list.
        k <= k_episode (the best cost seen during the episode)."""
        k, fam = self.problem.finish(self.G, self.best_family)
        ops = self.problem.certificate(self.G, fam)
        return {"k": k, "k_episode": self.best, "clusters": fam, "ops": ops,
                "initial": self.initial, "steps": self.t}
