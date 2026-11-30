"""
Best possible play of the game on tiny graphs, by breadth-first search over
its states (checkpoint M0, decisions N10, N18), and an unrestricted brute
force for 2-club (no exact method exists for it).

Question: do the game's rules (candidate operations, the fixed split rule,
locks, copies apart) still allow an optimal solution? Compare
`best_game_cost(G, game=...)` with the exact optimum: the cover ILP (CEVS),
the clique ILP (split-only) or `brute_force_twoclub` (2-club).
"""
from __future__ import annotations

import itertools
import time

import networkx as nx

from direct_conflict_rl.env import ConflictEnv


class SearchLimit(Exception):
    """The search needed more states or time than allowed."""


def best_game_cost(G: nx.Graph, max_depth, max_states=300_000, max_seconds=120, game=ConflictEnv):
    """Lowest cost (every operation, the plug-in's safe reductions [N20]
    included) with which the game can solve G, over agent move sequences of
    up to max_depth moves. Returns (cost, ops), or (None, None) if every
    solution needs more than max_depth moves. Raises SearchLimit on the
    state/time cap. The budget rule is switched off (it never helps: it only
    adds operations). Without reductions cost = number of moves, so the first
    solution found is optimal; with them a solution at depth d costs >= d, so
    the search goes on while a cheaper one is still possible. States with the
    same key have the same cost so far (k = copies made for split-only)."""
    env = game(G, budget_factor=1e9)
    if env.done:
        return env.k, list(env.ops)
    deadline = time.monotonic() + max_seconds
    seen = {env.key()}
    layer = [env]
    best, best_ops = None, None
    for depth in range(1, max_depth + 1):
        if best is not None and depth >= best:
            break
        nxt = []
        for state in layer:
            for i in range(len(state.candidates())):
                child = state.clone()
                child.step(i)
                if child.done:
                    if best is None or child.k < best:
                        best, best_ops = child.k, child.ops
                        if best == depth:          # no solution at this depth costs less
                            return best, best_ops
                    continue
                key = child.key()
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > max_states or time.monotonic() > deadline:
                    raise SearchLimit(f"limit reached at depth {depth} ({len(seen)} states)")
                nxt.append(child)
        layer = nxt
    return best, best_ops


# ----------------------------------------------------- 2-club brute force
def _canon(adj, origin):
    """State up to renaming copies (same idea as SplitGame.key)."""
    sig = {v: (origin[v], tuple(sorted(origin[y] for y in adj[v]))) for v in adj if adj[v]}
    rank, count = {}, {}
    for v in sorted(sig, key=lambda v: (sig[v], v)):
        c = count.get(sig[v][0], 0)
        rank[v] = (sig[v][0], c)
        count[sig[v][0]] = c + 1
    return tuple(sorted(tuple(sorted((rank[x], rank[y]))) for x in adj for y in adj[x] if x < y))


def _two_club_union(adj):
    for s in adj:
        d = {s: 0}
        frontier = [s]
        while frontier:
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in d:
                        d[y] = d[x] + 1
                        nxt.append(y)
            frontier = nxt
        if max(d.values()) > 2:
            return False
    return True


def brute_force_twoclub(G: nx.Graph, max_depth=6, max_states=2_000_000, max_seconds=120):
    """Exact 2-club cost by BFS over ALL deletions and ALL exclusive splits (any
    division of N(v) into two non-empty parts). Tiny graphs only. Returns the
    cost, or None if it is above max_depth. Raises SearchLimit on the caps."""
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adj = {i: set() for i in range(len(nodes))}
    for x, y in G.edges():
        adj[idx[x]].add(idx[y])
        adj[idx[y]].add(idx[x])
    origin = {i: i for i in adj}
    if _two_club_union(adj):
        return 0
    deadline = time.monotonic() + max_seconds
    seen = {_canon(adj, origin)}
    layer = [(adj, origin)]
    for depth in range(1, max_depth + 1):
        nxt = []
        for adj, origin in layer:
            children = []
            for x in adj:
                for y in adj[x]:
                    if x < y:
                        a = {v: set(s) for v, s in adj.items()}
                        a[x].discard(y)
                        a[y].discard(x)
                        children.append((a, origin))
            for v in adj:
                N = sorted(adj[v])
                if len(N) < 2:
                    continue
                first, others = N[0], N[1:]
                for r in range(0, len(others)):
                    for extra in itertools.combinations(others, r):
                        S1 = {first, *extra}
                        S2 = set(N) - S1
                        a = {w: set(s) for w, s in adj.items()}
                        new = max(a) + 1
                        for x in N:
                            a[x].discard(v)
                        a[v], a[new] = set(S1), set(S2)
                        for x in S1:
                            a[x].add(v)
                        for x in S2:
                            a[x].add(new)
                        o = dict(origin)
                        o[new] = origin[v]
                        children.append((a, o))
            for a, o in children:
                if _two_club_union(a):
                    return depth
                key = _canon(a, o)
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > max_states or time.monotonic() > deadline:
                    raise SearchLimit(f"limit reached at depth {depth} ({len(seen)} states)")
                nxt.append((a, o))
        layer = nxt
    return None
