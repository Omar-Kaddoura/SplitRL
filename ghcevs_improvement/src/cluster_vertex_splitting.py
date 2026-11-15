"""
Headroom-test code from the planning chat (SPLIT-ONLY variant).

Problem solved here: CLUSTER VERTEX SPLITTING (splits only, no edge edits),
inclusive splits (copies' neighborhoods may overlap). Equivalent to choosing
an edge clique cover C minimizing  sum_v (#cliques containing v - 1).

NOTE: this is NOT the same problem as the 2021 paper (CEVS: edge add/delete
+ exclusive splits). Reuse the structure (exact ILP, greedy, best-of-N,
generators), but a separate exact solver for CEVS is needed.
"""
import numpy as np, networkx as nx, itertools, random
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

E = lambda u, v: (u, v) if u < v else (v, u)


def base(G):
    return sum(1 for v in G if G.degree(v) > 0)


def exact(G, tl=60):
    """Optimal number of splits via ILP over all cliques (small graphs only)."""
    cl = [c for c in nx.enumerate_all_cliques(G) if len(c) >= 2]
    edges = {E(*e): i for i, e in enumerate(G.edges())}
    A = lil_matrix((len(edges), len(cl)))
    for j, c in enumerate(cl):
        for u, v in itertools.combinations(c, 2):
            A[edges[E(u, v)], j] = 1
    cost = np.array([len(c) for c in cl], float)
    r = milp(cost, constraints=LinearConstraint(A.tocsr(), lb=1),
             integrality=np.ones(len(cl)), bounds=Bounds(0, 1),
             options={"time_limit": tl})
    return (round(r.fun) - base(G)) if r.status == 0 else None


def cover_cost(G, cover):
    """Prune redundant memberships, verify the cover, return #splits."""
    cover = [set(c) for c in cover]
    changed = True
    while changed:
        changed = False
        for i, K in enumerate(cover):
            for v in list(K):
                if all(any(j != i and v in C and u in C for j, C in enumerate(cover))
                       for u in K if u != v):
                    K.discard(v)
                    changed = True
        cover = [K for K in cover if len(K) >= 2]
    assert all(any(u in K and v in K for K in cover) for u, v in G.edges())
    return sum(len(K) for K in cover) - base(G)


def greedy(G, mode="max", rnd=None):
    """Greedy clique cover.
    mode='max': pick clique covering most new edges; 'ratio': new edges per extra split.
    Pass rnd (random.Random) for randomized choices (used by best-of-N)."""
    U = {E(*e) for e in G.edges()}
    cover, seen = [], set()
    maxcl = [set(c) for c in nx.find_cliques(G) if len(c) >= 2]
    while U:
        best, bs = None, None
        cands = maxcl[:]
        if rnd:
            rnd.shuffle(cands)
        for K in cands:
            K = set(K)
            while True:  # trim vertices with no uncovered edge inside K
                keep = {v for v in K if any(E(v, u) in U for u in K if u != v)}
                if keep == K:
                    break
                K = keep
            new = sum(1 for u, v in itertools.combinations(K, 2) if E(u, v) in U)
            if new == 0:
                continue
            extra = sum(1 for v in K if v in seen)
            s = new if mode == "max" else new / (extra + 0.5)
            if rnd:
                s *= 1 + 0.3 * rnd.random()
            if bs is None or s > bs:
                bs, best = s, K
        cover.append(best)
        seen |= best
        U -= {E(u, v) for u, v in itertools.combinations(best, 2)}
    return cover_cost(G, cover)


def best_of_n(G, n=50, seed=0):
    r = random.Random(seed)
    return min(greedy(G, "ratio", r) for _ in range(n))


def planted(n, k, s, noise, rng):
    """k overlapping cliques of size s on n vertices, plus `noise` random edges."""
    G = nx.empty_graph(n)
    for _ in range(k):
        for u, v in itertools.combinations(rng.sample(range(n), s), 2):
            G.add_edge(u, v)
    for _ in range(noise):
        u, v = rng.sample(range(n), 2)
        G.add_edge(u, v)
    return G


if __name__ == "__main__":
    for name, G, want in [("P3", nx.path_graph(3), 1), ("K3", nx.complete_graph(3), 0),
                          ("star3", nx.star_graph(3), 2), ("C4", nx.cycle_graph(4), 4)]:
        assert exact(G) == want, name
    G = nx.gnp_random_graph(14, 0.5, seed=1)
    print("sanity checks passed | example n=14 p=0.5:",
          "opt", exact(G), "greedy", greedy(G), "best-of-50", best_of_n(G))
