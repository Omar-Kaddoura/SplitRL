"""
Independent checks of finished episodes for every problem plug-in (N18).

Written with plain Python sets and networkx, without the game's array code:
  1. the agent's operations are replayed from the original graph with the
     split rule re-implemented here, and must give the game's final graph
     (episodes that ended by the budget rule are replayed up to the forced ops);
  2. the final graph is checked against the target (cliques / 2-clubs), each
     component holds distinct original vertices, and every edge of the final
     graph is an edge of the original graph where only deletions / splits exist;
  3. the cost the game reports equals a cost recomputed from the final graph
     alone (so it is a real, achievable cost of the problem).
CEVS uses the stricter replay.verify_episode (it also checks locks and adds).
"""
from __future__ import annotations

import itertools
from collections import Counter

import networkx as nx

from direct_conflict_rl import replay as cevs_replay


def _start(G):
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adj = {i: set() for i in range(len(nodes))}
    for x, y in G.edges():
        if x != y:
            adj[idx[x]].add(idx[y])
            adj[idx[y]].add(idx[x])
    return adj, {i: i for i in adj}


def _p3(adj):
    return any(w not in adj[u] for v in adj for u, w in itertools.combinations(adj[v], 2))


def _far(adj):
    """True if some pair is at distance exactly 3."""
    for s in adj:
        d = {s: 0}
        frontier = [s]
        for depth in (1, 2, 3):
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in d:
                        d[y] = depth
                        nxt.append(y)
            frontier = nxt
        if any(v == 3 for v in d.values()):
            return True
    return False


def _sides(problem, adj, v, u, reach=1, var=0):
    N = adj[v]
    if problem == "twoclub" and reach >= 2:
        close = {x for x in N if x == u or x in adj[u] or (adj[u] & adj[x]) - {v}}
    else:
        close = {x for x in N if x == u or x in adj[u]}
    rest = N - close
    if problem == "splitonly" and var == 1:
        return close, rest | {x for x in close - {u} if adj[x] & rest}
    return close, rest


def replay(problem, G, ops, reach=1):
    """Replay the agent's ops (stops at the first forced op). Returns (adj, origin)."""
    adj, origin = _start(G)
    conflict = _far if problem == "twoclub" else _p3
    for op in ops:
        if op[0] in ("fdel", "fsplit"):
            break
        assert conflict(adj), f"operation after the graph was solved: {op}"
        if op[0] == "del":
            assert problem == "twoclub", f"{problem} has no deletions"
            _, a, b = op
            assert b in adj[a], f"delete of a non-edge: {op}"
            adj[a].discard(b)
            adj[b].discard(a)
        elif op[0] == "split":
            _, v, u, new = op[:4]
            var = op[4] if len(op) > 4 else 0
            assert var == 0 or problem == "splitonly", f"{problem} has one split rule: {op}"
            assert u in adj[v] and new not in adj, f"bad split: {op}"
            S1, S2 = _sides(problem, adj, v, u, reach, var)
            assert S2, f"split with an empty side: {op}"
            for x in adj[v]:
                adj[x].discard(v)
            adj[v], adj[new] = set(S1), set(S2)
            for x in S1:
                adj[x].add(v)
            for x in S2:
                adj[x].add(new)
            origin[new] = origin[v]
        else:
            raise AssertionError(f"{problem} has no operation {op}")
    return adj, origin


def verify_episode(G: nx.Graph, env):
    """Raise AssertionError if the finished episode of env (on G) is not valid."""
    problem = "twoclub" if env.name.startswith("twoclub") else env.name
    if problem in ("cevs", "cevs_top"):            # cevs_top (N24): CEVS with a shorter move list
        return cevs_replay.verify_episode(G, env)
    assert env.done
    reach = getattr(env, "split_reach", 1)
    s = env.summary()
    assert s["k"] == len(env.ops) == s["n_add"] + s["n_del"] + s["n_split"] + s["n_forced"]
    assert s["steps"] == s["n_add"] + s["n_del"] + s["n_split"] <= env.budget

    final = env.adjacency()
    origin = {x: int(env.origin[x]) for x in final}
    # 1. replay of the agent's operations
    adj, org = replay(problem, G, env.ops, reach)
    if not s["truncated"]:
        assert adj == final and org == origin, "replay differs from the game's final graph"

    # 2. target, distinct originals, edges from G
    H = nx.Graph()
    H.add_nodes_from(final)
    H.add_edges_from((x, y) for x in final for y in final[x] if x < y)
    nodes = sorted(G.nodes())
    for x, y in H.edges():
        assert G.has_edge(nodes[origin[x]], nodes[origin[y]]), "an edge that is not in G"
    comps = [set(c) for c in nx.connected_components(H)]
    for c in comps:
        assert len({origin[x] for x in c}) == len(c), "a component holds two copies of one vertex"
        sub = H.subgraph(c)
        if problem == "splitonly":
            assert sub.number_of_edges() == len(c) * (len(c) - 1) // 2, "a component is not a clique"
        else:
            assert len(c) == 1 or nx.diameter(sub) <= 2, "a component is not a 2-club"

    # 3. cost recomputed from the final graph
    copies = Counter(origin.values())
    splits = sum(m - 1 for m in copies.values())
    if problem == "splitonly":
        cover = [frozenset(nodes[origin[x]] for x in c) for c in comps if len(c) >= 2]
        for u, v in G.edges():
            assert any(u in C and v in C for C in cover), f"edge {(u, v)} is not covered"
        assert s["k"] == splits, f"cost {s['k']} != splits {splits}"
    else:
        deleted = G.number_of_edges() - H.number_of_edges()
        assert s["k"] == deleted + splits, f"cost {s['k']} != deletions {deleted} + splits {splits}"
    return True
