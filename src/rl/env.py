"""
RL environment for vertex splitting (Phase 2, checkpoint M0) [D40].

Improvement game in the style of ECO-DQN (Barrett et al., AAAI 2020): the
agent starts from a complete solution and, each step, picks ONE VERTEX; a
fixed rule then applies the best move for that vertex (Version A), even if
it makes the solution worse, so the agent can climb out of local optima.
Moves are reversible. Reward = improvement over the best score seen so far.

The game knows only vertices, clusters and moves. The cost of a move comes
from a problem plug-in; CEVS is the first plug-in (`CEVSProblem`), built on
the incremental cost bookkeeping of src/heuristics/local_search.ClusterState
(checked against a full recount in tests/test_baselines.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.exact.ilp import _clean, cevs_cost
from src.generators.base import certificate
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import ClusterState

N_FEATURES = 8


# ---------------------------------------------------------------- plug-ins
class CEVSProblem:
    """CEVS plug-in: cost k = sum_v (max(m_v,1) - 1) + sum_{u<v} |c_uv - e_uv|."""
    name = "cevs"

    def start(self, G):
        """Starting cluster family: GHCEVS's clusters."""
        return ghcevs(G).clusters

    def state(self, G, clusters):
        return ClusterState(G, clusters)

    def full_cost(self, G, family):
        return cevs_cost(G, family)

    def certificate(self, G, family):
        """Legal operation list that produces this family (for checking/reporting)."""
        return certificate(G, family)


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


def _kind(move):
    return {"add": 0, "move": 1, "remove": 2, "merge": 3, "new": 0}[move[0]]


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
           "mask": bool [n] vertices that have at least one move,
           "glob": float32 [3] global features}
    Vertex features (all scaled to about [-1, 1]):
      0 degree / max degree           4 best 'move' gain
      1 #clusters containing v / 4    5 best 'remove' gain
      2 best gain of any move         6 cost contribution of v / (1 + degree)
      3 best 'add/split' gain         7 steps since v was last chosen / T
    Gains are -(cost change) / (1 + degree), clipped to [-5, 5]: positive =
    improvement. Feature 6 is clipped to [0, 5].
    Global: (cost - best)/n, steps left / T, best / initial cost.
    """

    def __init__(self, G, problem="cevs", episode_factor=2.0, start_clusters=None, seed=0):
        self.G = G
        self.n = G.number_of_nodes()
        assert sorted(G.nodes()) == list(range(self.n))
        self.problem = PROBLEMS[problem]() if isinstance(problem, str) else problem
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
        return self._obs()

    def step(self, v):
        """Apply the best move for vertex v (Version A rule), even if it is uphill."""
        v = int(v)
        moves = self._moves()[v]
        info = {"vertex": v, "move": None, "delta": 0}
        if moves:
            move, delta = min(moves, key=lambda md: (md[1], str(md[0])))
            self.st.apply(move)
            info.update(move=move, delta=delta)
        self.last_chosen[v] = self.t
        self.t += 1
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
            self._moves_cache = [vertex_moves(self.st, v) for v in range(self.n)]
        return self._moves_cache

    def contribution(self, v):
        """Part of the cost that involves v: its extra copies + its wrong pairs."""
        st = self.st
        c = max(len(st.mem[v]), 1) - 1
        for u in range(self.n):
            if u != v:
                c += abs(st.C[v][u] - (u in st.adj[v]))
        return c

    def _obs(self):
        n, st = self.n, self.st
        x = np.zeros((n, N_FEATURES), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        moves = self._moves()
        for v in range(n):
            scale = 1.0 + self.deg[v]
            best = [None] * 4
            for mv, d in moves[v]:
                k = _kind(mv)
                g = float(np.clip(-d / scale, -5.0, 5.0))
                best[k] = g if best[k] is None else max(best[k], g)
            anyg = max([b for b in best if b is not None], default=0.0)
            mask[v] = bool(moves[v])
            x[v] = [
                self.deg[v] / self.maxdeg,
                len(st.mem[v]) / 4.0,
                anyg,
                best[0] or 0.0, best[1] or 0.0, best[2] or 0.0,
                min(5.0, self.contribution(v) / scale),
                min(1.0, (self.t - self.last_chosen[v]) / self.T),
            ]
        same = [(a, b) for S in st.cl.values() for a in S for b in S if a != b]
        same = np.array(same, dtype=np.int64).T if same else np.zeros((2, 0), np.int64)
        glob = np.array([(st.cost - self.best) / max(1, n), (self.T - self.t) / self.T,
                         self.best / max(1, self.initial)], dtype=np.float32)
        return {"x": x, "edges": self.edges, "same": same, "mask": mask, "glob": glob}

    # -- results --------------------------------------------------------------
    def result(self):
        """Best solution of the episode, cleaned [D40]: duplicate clusters and
        redundant single-vertex clusters are removed (this can only lower the
        cost), then scored with the full formula and turned into a legal op list.
        k <= k_episode (the best cost seen during the episode)."""
        fam = _clean(self.best_family)
        k = self.problem.full_cost(self.G, fam)
        ops = self.problem.certificate(self.G, fam)
        return {"k": k, "k_episode": self.best, "clusters": fam, "ops": ops,
                "initial": self.initial, "steps": self.t}
