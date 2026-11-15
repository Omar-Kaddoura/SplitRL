"""Tests for best-of-N and local search. Run: python3 -m tests.test_baselines  (or pytest)."""
import json
import random
from pathlib import Path

import networkx as nx

from src.core import check_legal, clusters, from_nx, is_cluster_graph
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import ClusterState, local_search
from tests.test_ghcevs import shared_cliques

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/generators.json").read_text())


def test_best_of_n():
    for fam in CFG["families"]:
        G = from_config(CFG, fam, 20, 0).graph
        gh = ghcevs(G)
        one, runs = best_of_n(G, n=1)
        assert runs == 1 and one.k == gh.k and one.ops == gh.ops   # run 0 = plain GHCEVS
        a, _ = best_of_n(G, n=20, seed=3)
        b, _ = best_of_n(G, n=20, seed=3)
        assert a.k <= gh.k and a.ops == b.ops                       # never worse; reproducible


def test_incremental_cost_matches_formula():
    rng = random.Random(0)
    for g in range(60):
        n = rng.randint(3, 12)
        G = nx.gnp_random_graph(n, rng.random(), seed=g)
        st = ClusterState(G, [set(rng.sample(range(n), rng.randint(2, n))) for _ in range(3)])
        for _ in range(40):
            v = rng.randrange(n)
            notin = [B for B in st.cl if v not in st.cl[B]]
            inn = list(st.mem[v])
            moves = ([("add", v, rng.choice(notin))] if notin else []) + \
                    ([("remove", v, rng.choice(inn))] if inn else []) + \
                    ([("move", v, rng.choice(inn), rng.choice(notin))] if notin and inn else []) + \
                    ([("merge", *rng.sample(list(st.cl), 2))] if len(st.cl) >= 2 else [])
            if moves:
                st.apply(rng.choice(moves))
                assert st.cost == cevs_cost(G, st.family())


def test_local_search_known_answers():
    G, A, B = shared_cliques(5, 5)                                  # opt: 1 split
    singletons = [frozenset([v]) for v in G]
    res = local_search(G, singletons, time_budget=5, max_iters=200)
    assert res.k == 1 and sorted(map(sorted, res.clusters)) == sorted([sorted(A), sorted(B)])
    res = local_search(nx.path_graph(3), [frozenset([v]) for v in range(3)], max_iters=50)
    assert res.k == 1


def test_local_search_valid_and_bounded():
    for fam in CFG["families"]:
        for seed in range(2):
            G = from_config(CFG, fam, 20, seed).graph
            gh = ghcevs(G)
            res = local_search(G, gh.clusters, time_budget=5, max_iters=30, seed=seed)
            opt = solve_cover(G).k
            assert opt <= res.k <= res.start_k <= gh.k
            adj, origin = check_legal(from_nx(G), res.ops, strict=True)
            assert is_cluster_graph(adj) and res.k == len(res.ops)
            assert sorted(map(sorted, clusters(adj, origin))) == \
                sorted(map(sorted, [C for C in res.clusters]))


def test_local_search_reproducible_with_iteration_budget():
    G = from_config(CFG, "ba", 40, 0).graph
    start = ghcevs(G).clusters
    a = local_search(G, start, time_budget=60, max_iters=20, seed=7)
    b = local_search(G, start, time_budget=60, max_iters=20, seed=7)
    assert a.k == b.k and a.clusters == b.clusters


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
