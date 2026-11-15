"""Checkpoint M0: the RL game is correct. Run: python3 -m tests.test_env  (or pytest)."""
import json
import random
from pathlib import Path

import networkx as nx
import numpy as np

from src.core import check_legal, from_nx, is_cluster_graph
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.rl.env import N_FEATURES, SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy, run_episode
from tests.test_ghcevs import shared_cliques

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/dense.json").read_text())


def check_result(G, res):
    adj, origin = check_legal(from_nx(G), res["ops"], strict=False)   # D21: same optimum either way
    assert is_cluster_graph(adj) and len(res["ops"]) == res["k"]
    assert res["k"] == cevs_cost(G, res["clusters"]) and res["k"] <= res["k_episode"]


def test_costs_always_match_full_recount():
    rng = random.Random(0)
    for g in range(40):
        G = nx.gnp_random_graph(rng.randint(5, 16), rng.choice([0.2, 0.4, 0.6]), seed=g)
        env = SplitEnv(G, seed=g)
        obs = env.reset()
        pol = RandomPolicy(seed=g)
        best_seen = env.st.cost
        for _ in range(env.T):
            r = env.step(pol.act(obs))
            obs = r.obs
            assert env.st.cost == cevs_cost(G, env.st.family())       # incremental == full
            best_seen = min(best_seen, env.st.cost)
            assert env.best == best_seen
        check_result(G, env.result())


def test_observation_shapes():
    G = from_config(CFG, "er30", 40, 0).graph
    env = SplitEnv(G)
    obs = env.reset()
    n = G.number_of_nodes()
    assert obs["x"].shape == (n, N_FEATURES) and obs["x"].dtype == np.float32
    assert obs["edges"].shape == (2, 2 * G.number_of_edges())
    assert obs["mask"].shape == (n,) and obs["mask"].any()
    assert obs["same"].shape[0] == 2 and obs["glob"].shape == (3,)
    assert np.isfinite(obs["x"]).all() and np.abs(obs["x"]).max() <= 5.0


def test_rewards_add_up_to_the_improvement():
    G = from_config(CFG, "er50", 40, 1).graph
    env = SplitEnv(G, seed=1)
    res, total, costs = run_episode(env, RandomPolicy(seed=1))
    assert abs(total * G.number_of_nodes() - (res["initial"] - res["k_episode"])) < 1e-6
    assert res["k_episode"] == min(costs) and res["k"] <= res["k_episode"]


def test_greedy_reaches_known_optimum_on_small_graphs():
    G, _, _ = shared_cliques(5, 5)                       # optimum 1 (one split)
    env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G], episode_factor=4)
    res, _, _ = run_episode(env, GreedyPolicy(seed=0))
    check_result(G, res)
    assert res["k"] == 1
    rng = random.Random(3)
    for g in range(10):
        G = nx.gnp_random_graph(rng.randint(6, 12), 0.5, seed=50 + g)
        opt = solve_cover(G).k
        env = SplitEnv(G, episode_factor=4, seed=g)
        res, _, _ = run_episode(env, GreedyPolicy(seed=g))
        check_result(G, res)
        assert opt <= res["k"] <= env.initial


def test_greedy_variants():
    G = from_config(CFG, "er30", 40, 0).graph
    for tabu, eps in [(0, 0.0), (1, 0.0), (8, 0.1)]:
        pol = GreedyPolicy(tabu=tabu, eps=eps, seed=0)
        res, _, _ = run_episode(SplitEnv(G, seed=0), pol)
        check_result(G, res)
        assert len(pol.recent) <= tabu                     # tabu=0 keeps no list (D44 fix)
    a = run_episode(SplitEnv(G, seed=1), GreedyPolicy(tabu=5, eps=0.0, seed=1))
    b = run_episode(SplitEnv(G, seed=1), GreedyPolicy(tabu=5, seed=1))
    assert a[2] == b[2]                                    # eps=0 behaves exactly as before


def test_episodes_are_reproducible():
    G = from_config(CFG, "planted_dense", 40, 0).graph
    a = run_episode(SplitEnv(G, seed=4), RandomPolicy(seed=4))
    b = run_episode(SplitEnv(G, seed=4), RandomPolicy(seed=4))
    assert a[2] == b[2] and a[0]["k"] == b[0]["k"]


def test_wrong_pair_counts_match_plain_state():
    """D66: the game state keeps the same counts and costs as ClusterState, and its
    O(1) cost share equals the O(n) formula, along random and greedy games."""
    from src.heuristics.local_search import ClusterState
    rng = random.Random(3)
    for g in range(30):
        G = nx.gnp_random_graph(rng.randint(5, 18), rng.choice([0.2, 0.4, 0.6]), seed=100 + g)
        env = SplitEnv(G, seed=g)
        obs = env.reset()
        plain = ClusterState(G, env.start_clusters if env.start_clusters is not None else env.problem.start(G))
        pol = RandomPolicy(seed=g) if g % 2 else GreedyPolicy(seed=g)
        for _ in range(env.T):
            r = env.step(pol.act(obs))
            obs = r.obs
            if r.info["move"] is not None:
                plain.apply(r.info["move"])
            st = env.st
            assert st.cost == plain.cost and st.C == plain.C
            for v in range(st.n):
                slow = max(len(st.mem[v]), 1) - 1 + sum(abs(st.C[v][u] - (u in st.adj[v])) for u in range(st.n) if u != v)
                assert env.contribution(v) == slow, (g, v)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
