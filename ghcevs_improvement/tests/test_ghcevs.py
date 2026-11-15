"""Unit tests for GHCEVS. Run: python3 -m tests.test_ghcevs  (or pytest)."""
import itertools
import random

import networkx as nx

from src.core import clusters, from_nx, is_cluster_graph, replay
from src.heuristics.ghcevs import cost_add, cost_del, ghcevs, is_splitting_triple, label


def shared_cliques(a, b):
    """K_a and K_b sharing exactly vertex 0."""
    G = nx.complete_graph(a)
    B = [0] + list(range(a, a + b - 1))
    G.add_edges_from(itertools.combinations(B, 2))
    return G, set(range(a)), set(B)


def k5_pendant():
    G = nx.complete_graph(5)
    G.add_edge(0, 5)
    return G


def check_valid(G, res):
    adj0 = from_nx(G)
    adj, origin = replay(adj0, res.ops)
    assert adj == res.adj and origin == res.origin
    assert is_cluster_graph(res.adj)
    assert res.k == len(res.ops) == res.n_add + res.n_del + res.n_split
    assert set(origin.values()) == set(adj0)          # no vertex lost
    assert len(res.adj) == len(adj0) + res.n_split
    for C in clusters(res.adj):                        # copies never share a cluster
        assert len({origin[x] for x in C}) == len(C)


# ---------------------------------------------------------------- helpers
def test_labels():
    adj = from_nx(k5_pendant())
    assert label(adj, 0, 5) == "perm"                  # pendant edge: 2/1
    assert label(adj, 1, 5) == "forb"                  # 1/4 <= .25 and 1/1 >= .75
    assert label(adj, 1, 5, prefer="perm") == "perm"   # ...precedence decides
    adj = from_nx(nx.path_graph(3))
    assert label(adj, 0, 2) == "perm"                  # non-edge, 1/1: should join
    adj = from_nx(shared_cliques(5, 5)[0])
    assert is_splitting_triple(adj, 1, 0, 5)
    adj = from_nx(shared_cliques(4, 4)[0])
    assert not is_splitting_triple(adj, 1, 0, 4)       # 1/3 > 0.25


def test_costs():
    adj = from_nx(nx.path_graph(3))
    assert cost_add(adj, 0, 2) == 1 and cost_del(adj, 0, 1) == 1
    adj = from_nx(k5_pendant())
    assert cost_add(adj, 1, 5) == 4                    # 5 must join 1,2,3,4
    assert cost_del(adj, 0, 1) == 4                    # 1 + cut {2,3,4} from one side
    assert cost_del(adj, 0, 5) == 1


# ---------------------------------------------------------------- known answers
def test_already_clusters():
    for G in [nx.empty_graph(4), nx.complete_graph(6),
              nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(4))]:
        res = ghcevs(G)
        check_valid(G, res)
        assert res.k == 0


def test_p3():
    for split in (True, False):
        res = ghcevs(nx.path_graph(3), allow_split=split)
        check_valid(nx.path_graph(3), res)
        assert res.ops == [("add", 0, 2)]              # tie -> add (paper order)


def test_k5_minus_edge():
    G = nx.complete_graph(5)
    G.remove_edge(0, 1)
    res = ghcevs(G)
    check_valid(G, res)
    assert res.ops == [("add", 0, 1)]


def test_two_k5_share_vertex_split():
    G, A, B = shared_cliques(5, 5)
    res = ghcevs(G)
    check_valid(G, res)
    assert (res.k, res.n_split) == (1, 1)
    assert sorted(map(sorted, res.clusters)) == sorted([sorted(A), sorted(B)])


def test_two_k5_share_vertex_no_split():
    G, _, _ = shared_cliques(5, 5)
    res = ghcevs(G, allow_split=False)
    check_valid(G, res)
    assert res.n_split == 0 and res.k >= 4             # optimum without splits = 4


def test_k5_pendant():
    G = k5_pendant()
    res = ghcevs(G)                                    # splitting triple (1, 0, 5)
    check_valid(G, res)
    assert (res.k, res.n_split) == (1, 1)
    res = ghcevs(G, allow_split=False)                 # cheapest edit: delete 05
    check_valid(G, res)
    assert res.ops == [("del", 0, 5)]
    res = ghcevs(G, prefer="perm")                     # (1,5) 'perm': no split, delete 05
    check_valid(G, res)
    assert res.ops == [("del", 0, 5)]
    res = ghcevs(G, prefer="perm", respect_labels=True)  # only 'add' unblocked:
    check_valid(G, res)                                  # pendant pulled into K5
    assert (res.k, res.n_add) == (4, 4)


def test_star3():
    # Hand trace: tie on (1,0,2) -> add 12; then (1,0,3): del 03 costs 1 < 2.
    G = nx.star_graph(3)
    res = ghcevs(G)
    check_valid(G, res)
    assert res.ops == [("add", 1, 2), ("del", 0, 3)]  # optimal (k = 2)
    # With label constraints, 01 and 03 are 'perm' -> forced adds, k = 3.
    res = ghcevs(G, respect_labels=True)
    check_valid(G, res)
    assert (res.k, res.n_add) == (3, 3)


def test_max_splits():
    G = nx.complete_graph(5)
    for base in (5, 9):                                # chain of three K5s
        G.add_edges_from(itertools.combinations([base - 1] + list(range(base, base + 4)), 2))
    assert ghcevs(G).n_split == 2
    res = ghcevs(G, max_splits=1)
    check_valid(G, res)
    assert res.n_split == 1


# ---------------------------------------------------------------- properties
def test_random_graphs_valid():
    rng = random.Random(0)
    for i in range(150):
        n = rng.randint(3, 25)
        G = nx.gnp_random_graph(n, rng.choice([0.1, 0.3, 0.5, 0.8]), seed=i)
        for kw in ({}, {"allow_split": False}, {"respect_labels": True},
                   {"prefer": "perm"}, {"rng": random.Random(i)}):
            check_valid(G, ghcevs(G, **kw))


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
