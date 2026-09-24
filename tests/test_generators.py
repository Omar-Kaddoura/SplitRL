"""Tests for graph generators. Run: python3 -m tests.test_generators  (or pytest)."""
import json
import random
from pathlib import Path

import networkx as nx

from src.core import clusters, from_nx, is_cluster_graph, replay
from src.generators import certificate, from_config, make
from src.heuristics.ghcevs import ghcevs

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/generators.json").read_text())


def same(a, b):
    return (set(a.graph.edges()) == set(b.graph.edges())
            and a.graph.number_of_nodes() == b.graph.number_of_nodes()
            and a.communities == b.communities)


def check_certificate(inst):
    adj, origin = replay(from_nx(inst.graph), inst.cert_ops)
    assert is_cluster_graph(adj)
    assert sorted(map(sorted, clusters(adj, origin))) == sorted(map(sorted, inst.communities))
    assert inst.k_upper == len(inst.cert_ops)


def test_certificate_known_answers():
    # Two K5s sharing vertex 0: one split, no flips.
    G = nx.complete_graph(5)
    G.add_edges_from((a, b) for a in [0, 5, 6, 7, 8] for b in [0, 5, 6, 7, 8] if a < b)
    ops = certificate(G, [frozenset(range(5)), frozenset([0, 5, 6, 7, 8])])
    assert [o[0] for o in ops] == ["split"]
    # Two K4s sharing the edge {0,1}: 2 splits + 1 add (the 01 edge is needed twice).
    G = nx.Graph()
    A, B = [0, 1, 2, 3], [0, 1, 4, 5]
    G.add_edges_from((a, b) for C in (A, B) for a in C for b in C if a < b)
    ops = certificate(G, [frozenset(A), frozenset(B)])
    assert sorted(o[0] for o in ops) == ["add", "split", "split"]
    # Nested communities {0,1,2} and {0,1}: split side would be empty -> handled.
    G = nx.complete_graph(3)
    ops = certificate(G, [frozenset([0, 1, 2]), frozenset([0, 1])])
    adj, origin = replay(from_nx(G), ops)
    assert sorted(map(sorted, clusters(adj, origin))) == [[0, 1], [0, 1, 2]]
    # Noise only: path 0-1-2 with community {0,1,2} -> one add.
    assert certificate(nx.path_graph(3), [frozenset([0, 1, 2])]) == [("add", 0, 2)]


def test_planted_certificates():
    rng = random.Random(0)
    for s in range(60):
        inst = make("planted", s, n=rng.randint(10, 60), smin=rng.randint(2, 4),
                    smax=rng.randint(5, 9), overlap=rng.choice([0, 0.1, 0.3]),
                    om=rng.choice([2, 3]), p_del=rng.choice([0, 0.05, 0.2]),
                    p_add=rng.choice([0, 0.02, 0.05]))
        check_certificate(inst)
        assert set().union(*inst.communities) == set(inst.graph.nodes())


def test_planted_noiseless_bound():
    # No noise, no overlap -> the graph is already the ground truth, k = 0.
    inst = make("planted", 1, n=30, smin=3, smax=6, overlap=0.0)
    assert inst.k_upper == 0 and is_cluster_graph(from_nx(inst.graph))
    # No noise: k_upper = sum(m_v - 1) splits + sum(c_uv - 1) extra adds.
    inst = make("planted", 2, n=30, smin=4, smax=6, overlap=0.3, om=2)
    mem = {v: sum(v in C for C in inst.communities) for v in inst.graph}
    pair = {}
    for C in inst.communities:
        for a in C:
            for b in C:
                if a < b:
                    pair[a, b] = pair.get((a, b), 0) + 1
    assert inst.k_upper == sum(m - 1 for m in mem.values()) + sum(c - 1 for c in pair.values())


def test_config_all_families_deterministic():
    for fam in CFG["families"]:
        for n in CFG["sizes"]:
            a, b = from_config(CFG, fam, n, 7), from_config(CFG, fam, n, 7)
            c = from_config(CFG, fam, n, 8)
            assert a.graph.number_of_nodes() == n
            assert same(a, b) and not same(a, c), (fam, n)
            if fam == "er":
                assert nx.is_connected(a.graph)
            if a.cert_ops is not None:
                check_certificate(a)


def test_ghcevs_runs_on_all_families():
    for fam in CFG["families"]:
        inst = from_config(CFG, fam, 20, 0)
        res = ghcevs(inst.graph)
        assert is_cluster_graph(res.adj)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
