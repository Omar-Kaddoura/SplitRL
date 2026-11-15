"""Tests for Version B (agent picks vertex and move type, D46). Needs PyTorch.
Run: python3 -m tests.test_version_b  (or pytest)."""
import random

import networkx as nx
import numpy as np
import torch

from src.exact.ilp import cevs_cost
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import Agent, LearnedPolicy, NStepBuffer, Replay
from src.rl.env import KINDS_B, N_FEATURES, N_FEATURES_B, SplitEnv, vertex_moves
from src.rl.model import collate
from src.rl.policies import RandomPolicy
from src.rl.runners import play_steps

K = len(KINDS_B)


def test_mask_matches_moves_and_costs_match_full_recount():
    rng = random.Random(0)
    for g in range(25):
        G = nx.gnp_random_graph(rng.randint(5, 16), rng.choice([0.3, 0.5]), seed=g)
        env = SplitEnv(G, seed=g, mode="vertex_move")
        obs = env.reset()
        assert obs["x"].shape == (G.number_of_nodes(), N_FEATURES_B) and obs["mask"].shape == (K * G.number_of_nodes(),)
        pol = RandomPolicy(seed=g)                     # random over valid (vertex, type) actions
        for _ in range(env.T):
            for v in range(env.n):                     # mask says exactly which types v has
                kinds = {mv[0] for mv, _ in vertex_moves(env.st, v)}
                assert {KINDS_B[k] for k in range(K) if obs["mask"][v * K + k]} == kinds
            a = pol.act(obs)
            r = env.step(a)
            assert r.info["kind"] == KINDS_B[a % K] and r.info["vertex"] == a // K
            obs = r.obs
            assert env.st.cost == cevs_cost(G, env.st.family())


def test_chosen_move_is_best_of_its_type():
    G = nx.gnp_random_graph(14, 0.45, seed=3)
    env = SplitEnv(G, start_clusters=ghcevs(G).clusters, seed=0, mode="vertex_move")
    obs = env.reset()
    for a in np.flatnonzero(obs["mask"])[:10]:
        v, k = divmod(int(a), K)
        best = min(d for mv, d in vertex_moves(env.st, v) if mv[0] == KINDS_B[k])
        env2 = SplitEnv(G, start_clusters=ghcevs(G).clusters, seed=0, mode="vertex_move")
        env2.reset()
        assert env2.step(a).info["delta"] == best


def test_version_a_unchanged():
    G = nx.gnp_random_graph(12, 0.5, seed=1)
    obs = SplitEnv(G, seed=0).reset()
    assert obs["x"].shape == (12, N_FEATURES) and obs["mask"].shape == (12,)
    assert Agent(seed=0).online.adv[-1].out_features == 1          # M2 checkpoints still load


def test_agent_learns_and_plays_version_b():
    rng = np.random.default_rng(0)
    agent = Agent(seed=0, target_every=20, mode="vertex_move")
    replay = Replay(5000, seed=0)
    for ep in range(5):
        G = nx.gnp_random_graph(int(rng.integers(8, 12)), 0.5, seed=ep)
        env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G], episode_factor=2, mode="vertex_move")
        obs, buf, done = env.reset(), NStepBuffer(3, 0.95), False
        while not done:
            a = agent.act([obs], eps=0.5)[0]
            assert obs["mask"][a]                                     # only valid actions
            r = env.step(a)
            replay.add(buf.push(obs, a, r.reward, r.obs, r.done))
            obs, done = r.obs, r.done
    assert all(np.isfinite([agent.learn(replay, 32) for _ in range(30)]))
    obs = [SplitEnv(nx.gnp_random_graph(n, 0.4, seed=n), mode="vertex_move").reset() for n in (7, 11, 9)]
    with torch.no_grad():                                             # batched == one by one
        g = collate(obs)
        qb = agent.online(g)
        for i, o in enumerate(obs):
            assert torch.allclose(qb[g.aptr[i]:g.aptr[i + 1]], agent.online(collate([o])), atol=1e-5)
    G = nx.gnp_random_graph(20, 0.4, seed=7)
    gh = ghcevs(G)
    k, fam, steps = play_steps(G, LearnedPolicy(agent), gh.clusters, 2.0)
    assert k <= cevs_cost(G, gh.clusters) and k == cevs_cost(G, fam) and steps == 40


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
