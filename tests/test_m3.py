"""Tests for the M3 evaluation (no trained agents needed). Needs PyTorch and the PACE data.
Run: python3 -m tests.test_m3  (or pytest)."""
import json
from pathlib import Path

import networkx as nx

from src.exact.ilp import cevs_cost
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import Agent

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/rl_m3.json").read_text())


def test_test_set():
    from experiments.eval_m3 import test_graphs
    items = test_graphs(CFG)
    keys = {(x[1], x[2], x[3]) for x in items}
    assert len(keys) == len(items)                                 # no duplicates
    assert all(x[2] >= 41 for x in items)                          # all bigger than training (20-40)
    assert sum(1 for x in items if x[1] == "er50") == 45
    assert sum(1 for x in items if x[1].startswith("pace:")) > 0
    assert len({x[0] for x in items[:11]}) == 11                   # interleaved: first 11 rows = 11 groups
    G = items[0][4]()
    assert G.number_of_nodes() == items[0][2]


def test_evaluate_graph_small():
    from experiments.eval_m3 import evaluate_graph
    G = nx.gnp_random_graph(20, 0.4, seed=1)
    agents = {"A": (Agent(seed=0), [Agent(seed=1), Agent(seed=2)]),
              "B": (Agent(seed=0, mode="vertex_move"), [Agent(seed=1, mode="vertex_move")])}
    cfg = dict(CFG, time_budget_per_node=[0.01])                    # 0.2 s per method
    row = evaluate_graph(G, agents, cfg)
    k0 = cevs_cost(G, ghcevs(G).clusters)
    for c in ["greedy_h1", "A_h1", "B_h1", "greedy_t0.01n", "A_t0.01n", "B_t0.01n", "ils_t0.01n"]:
        assert row[c] <= k0, c                                     # never worse than the start
    assert row["best_known"] == min(v for c, v in row.items() if not c.endswith("_games"))


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
