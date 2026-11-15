"""Tests for M2 helpers (no training). Run: python3 -m tests.test_rl_m2  (or pytest)."""
import json
import time
from pathlib import Path

import numpy as np

from src.exact.ilp import cevs_cost
from src.heuristics.ghcevs import ghcevs
from src.rl.policies import GreedyPolicy, RandomPolicy
from src.rl.runners import play_steps, play_time, sample_graph

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/rl_m2.json").read_text())


def test_sample_graph_respects_ranges():
    rng = np.random.default_rng(0)
    for _ in range(30):
        G = sample_graph(rng, CFG["train_graphs"])
        assert 20 <= G.number_of_nodes() <= 40
        assert sorted(G.nodes()) == list(range(G.number_of_nodes()))


def test_play_steps_never_worse_than_start():
    rng = np.random.default_rng(1)
    for i in range(6):
        G = sample_graph(rng, CFG["train_graphs"])
        gh = ghcevs(G)
        k, fam, steps = play_steps(G, GreedyPolicy(seed=i), gh.clusters, 2.0, seed=i)
        assert k <= cevs_cost(G, gh.clusters) and k == cevs_cost(G, fam) and steps == 2 * G.number_of_nodes()


def test_play_time_respects_budget():
    rng = np.random.default_rng(2)
    G = sample_graph(rng, CFG["train_graphs"])
    gh = ghcevs(G)
    t0 = time.perf_counter()
    k, fam, games, steps = play_time(G, lambda i: RandomPolicy(seed=i), gh.clusters, 1.0)
    took = time.perf_counter() - t0
    assert 1.0 <= took < 2.5 and games >= 1 and steps >= 1
    assert k <= cevs_cost(G, gh.clusters) and k == cevs_cost(G, fam)


def test_test_set_is_built():
    from experiments.eval_m2 import test_instances
    items = list(test_instances(CFG))
    synthetic = [x for x in items if x[0] == "test"]
    assert len(synthetic) == 3 * 3 * 10
    G = synthetic[0][4]()
    assert G.number_of_nodes() == 20
    keys = {(x[0], x[1], x[2], x[3]) for x in items}
    assert len(keys) == len(items)                     # no duplicate graphs


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
