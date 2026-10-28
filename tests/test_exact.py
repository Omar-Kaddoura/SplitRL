"""Tests for the exact CEVS solvers. Run: python3 -m tests.test_exact  (or pytest).
The large brute-force validation is experiments/validate_exact.py."""
import itertools
import json
import random
from pathlib import Path

import networkx as nx

from src.core import check_legal, clusters, from_nx, is_cluster_graph
from src.exact.brute_force import brute_force_k
from src.exact.cover_ilp import candidate_clusters, solve_cover
from src.exact.ilp import cevs_cost, solve_ilp
from src.generators import certificate, from_config
from src.heuristics.ghcevs import ghcevs
from tests.test_ghcevs import k5_pendant, shared_cliques

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/generators.json").read_text())


def check_solution(G, res):
    """Optimal, legal op sequence (strict splits), ends in res.clusters."""
    assert res.optimal and res.k == len(res.ops) == cevs_cost(G, res.clusters)
    adj, origin = check_legal(from_nx(G), res.ops, strict=True)
    assert is_cluster_graph(adj)
    assert sorted(map(sorted, clusters(adj, origin))) == sorted(map(sorted, res.clusters))


def test_known_answers():
    G55, _, _ = shared_cliques(5, 5)
    G44e = nx.Graph([(a, b) for C in ([0, 1, 2, 3], [0, 1, 4, 5])
                     for a, b in itertools.combinations(C, 2)])        # two K4s sharing edge 01
    cases = [("P3", nx.path_graph(3), 1), ("K5", nx.complete_graph(5), 0),
             ("empty", nx.empty_graph(4), 0), ("two K5 share a vertex", G55, 1),
             ("K5 + pendant", k5_pendant(), 1), ("star3", nx.star_graph(3), 2),
             ("C4", nx.cycle_graph(4), 2), ("C5", nx.cycle_graph(5), 3),
             ("two K4 share an edge", G44e, 3)]           # 2 splits + 1 add, or 4 deletes -> 3
    for name, G, want in cases:
        for solver in (solve_cover, solve_ilp):
            res = solver(G)
            assert res.k == want, (name, solver.__name__, res.k)
            check_solution(G, res)


def test_split_is_used_when_cheapest():
    G, A, B = shared_cliques(6, 6)
    res = solve_cover(G)
    assert (res.k, res.n_split) == (1, 1)
    assert sorted(map(sorted, res.clusters)) == sorted([sorted(A), sorted(B)])


def test_cost_formula_matches_certificate():
    rng = random.Random(0)
    for i in range(200):
        n = rng.randint(2, 12)
        G = nx.gnp_random_graph(n, rng.random(), seed=i)
        fam = [frozenset(rng.sample(range(n), rng.randint(2, n))) for _ in range(rng.randint(1, 4))]
        fam = list(dict.fromkeys(fam))
        fam += [frozenset([v]) for v in range(n) if not any(v in C for C in fam)]
        assert cevs_cost(G, fam) == len(certificate(G, fam))


def test_candidates_match_exhaustive():
    rng = random.Random(1)
    for i in range(30):
        n = rng.randint(4, 11)
        G = nx.gnp_random_graph(n, rng.choice([0.2, 0.4, 0.6, 0.8]), seed=i)
        want = {frozenset(C) for r in range(1, n + 1) for C in itertools.combinations(range(n), r)
                if all(len(C) <= 2 * len(set(G[v]) & set(C)) + 1 for v in C)
                and (r == 1 or nx.is_connected(G.subgraph(C)))}
        got, _ = candidate_clusters(G)
        assert len(got) == len(set(got)) and set(got) == want, i


def test_solvers_agree_with_brute_force():
    rng = random.Random(2)
    for i in range(25):
        G = nx.gnp_random_graph(rng.randint(3, 6), rng.choice([0.3, 0.5, 0.7]), seed=100 + i)
        k = solve_cover(G).k
        assert solve_ilp(G).k == k == brute_force_k(G, max_k=k) == brute_force_k(G, max_k=k, strict=True)


def test_generated_instances():
    for fam in CFG["families"]:
        for seed in range(2):
            inst = from_config(CFG, fam, 20, seed)
            res = solve_cover(inst.graph)
            check_solution(inst.graph, res)
            assert res.k <= ghcevs(inst.graph).k
            if inst.k_upper is not None:
                assert res.k <= inst.k_upper



def test_time_limit_covers_candidate_listing():
    """D64 fix: on a graph too dense to list in time, solve_cover stops near its limit."""
    import time
    G = nx.gnp_random_graph(300, 0.3, seed=0)
    t0 = time.perf_counter()
    try:
        solve_cover(G, time_limit=2)
        raise AssertionError("listing a dense 300-node graph should not finish in 2 s")
    except RuntimeError as e:
        assert "time limit" in str(e)
    assert time.perf_counter() - t0 < 30


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
