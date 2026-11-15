"""Tests for the 2CCEDVS heuristic. Run: python3 -m tests.test_twoclub  (or pytest)."""
import itertools
import random

import networkx as nx

from src.core import check_legal, from_nx
from src.heuristics.twoclub import (cluster_cost, is_two_club, is_two_club_graph,
                                    two_club_cevs, walk_order, walk_probs)


def check_valid(G, res):
    adj, origin = check_legal(from_nx(G), res.ops, strict=False)
    assert adj == res.adj and origin == res.origin
    assert all(op[0] in ("del", "split") for op in res.ops)        # no edge additions
    assert is_two_club_graph(res.adj)
    assert res.k == len(res.ops) == res.n_del + res.n_split
    assert set(origin.values()) == set(G.nodes())
    # every original vertex is in at least one cluster
    assert set().union(*res.clusters) == set(G.nodes())


def test_two_club_check():
    adj = from_nx(nx.star_graph(4))
    assert is_two_club(adj, adj.keys())                       # star: diameter 2
    adj = from_nx(nx.path_graph(4))
    assert not is_two_club(adj, adj.keys())                   # P4: diameter 3
    adj = from_nx(nx.cycle_graph(5))
    assert is_two_club(adj, adj.keys())                       # C5: diameter 2
    adj = from_nx(nx.cycle_graph(6))
    assert not is_two_club(adj, adj.keys())                   # C6: diameter 3
    # induced diameter: a, c share neighbour b, but b is not in X
    adj = from_nx(nx.path_graph(3))
    assert not is_two_club(adj, {0, 2})


def test_cost():
    adj = from_nx(nx.path_graph(4))                           # 0-1-2-3
    assert cluster_cost(adj, {0, 1}) == 1 / 2                 # vertex 1 has outside edge
    assert cluster_cost(adj, {0, 1, 2, 3}) == 0


def test_already_two_clubs_cost_nothing():
    for G in [nx.empty_graph(3), nx.star_graph(5), nx.cycle_graph(5), nx.complete_graph(6),
              nx.disjoint_union(nx.star_graph(3), nx.cycle_graph(5))]:
        res = two_club_cevs(G)
        check_valid(G, res)
        assert res.k == 0, G


def test_paths_and_known_answers():
    res = two_club_cevs(nx.path_graph(4))                     # needs exactly 1 operation
    check_valid(nx.path_graph(4), res)
    assert res.k == 1
    # two 4-stars whose centres are joined: one deletion separates them
    G = nx.star_graph(4)
    G.add_edges_from((5, j) for j in range(6, 10))
    G.add_edge(0, 5)
    res = two_club_cevs(G)
    check_valid(G, res)
    assert res.k == 1


def test_walk_ranks_seed_neighbourhood_first():
    # seed 0 inside a 5-clique; a long tail hangs off vertex 4
    G = nx.complete_graph(5)
    G.add_edges_from([(4, 5), (5, 6), (6, 7)])
    order = walk_order(from_nx(G), 0)
    assert set(order[:5]) == set(range(5))


def test_walk_is_a_distribution():
    rng = random.Random(3)
    for i in range(60):
        G = nx.gnp_random_graph(rng.randint(1, 60), rng.choice([0.05, 0.2, 0.5]), seed=i)
        adj = from_nx(G)
        for v in adj:
            nodes, p = walk_probs(adj, v)
            assert abs(p.sum() - 1) < 1e-9 and (p >= -1e-12).all()


def test_random_graphs_valid():
    rng = random.Random(0)
    for i in range(200):
        n = rng.randint(2, 40)
        G = nx.gnp_random_graph(n, rng.choice([0.05, 0.1, 0.2, 0.4, 0.7]), seed=i)
        res = two_club_cevs(G)
        check_valid(G, res)
        assert res.k <= G.number_of_edges()                   # sanity: no worse than deleting every edge


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
