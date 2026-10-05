"""Tests for the Q-network and DQN (M1). Needs PyTorch.
Run: python3 -m tests.test_rl_agent  (or pytest)."""
import io

import networkx as nx
import numpy as np
import torch

from src.rl.dqn import Agent, LearnedPolicy, NStepBuffer, Replay
from src.rl.env import SplitEnv
from src.rl.model import MASKED, QNet, collate
from src.rl.policies import run_episode


def some_obs(k=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        G = nx.gnp_random_graph(int(rng.integers(6, 14)), 0.4, seed=seed * 10 + i)
        env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G])
        out.append(env.reset())
    return out


def test_collate_offsets_and_shapes():
    obs = some_obs()
    g = collate(obs)
    n = sum(o["x"].shape[0] for o in obs)
    assert g.x.shape == (n, obs[0]["x"].shape[1]) and g.batch.shape == (n,)
    assert g.ptr[-1] == n and g.glob.shape == (3, 3)
    assert int(g.orig.max()) < n and g.orig.shape[1] == sum(o["edges"].shape[1] for o in obs)


def test_batched_equals_single():
    torch.manual_seed(0)
    net = QNet().eval()
    obs = some_obs(4, seed=1)
    with torch.no_grad():
        qb = net(collate(obs))
        g = collate(obs)
        for i, o in enumerate(obs):
            qs = net(collate([o]))
            assert torch.allclose(qb[g.ptr[i]:g.ptr[i + 1]], qs, atol=1e-5)


def test_masked_vertices_never_chosen():
    obs = some_obs(2, seed=2)
    obs[0]["mask"][:] = False
    obs[0]["mask"][1] = True
    agent = Agent(seed=0)
    for _ in range(20):
        assert agent.act(obs, eps=0.0)[0] == 1
        assert agent.act(obs, eps=1.0)[0] == 1
    q = agent.online(collate(obs))
    assert float(q[0]) <= MASKED / 2


def test_nstep_returns():
    b = NStepBuffer(n=3, gamma=0.5)
    out = []
    for t, r in enumerate([1.0, 2.0, 4.0, 8.0]):
        out += b.push(f"s{t}", t, r, f"s{t + 1}", done=(t == 3))
    # first transition: 1 + .5*2 + .25*4 = 3, bootstraps from s3 with gamma^3
    assert out[0][0] == "s0" and abs(out[0][2] - 3.0) < 1e-9 and out[0][3] == "s3" and out[0][5] == 0.125
    # episode end flushes the tail: s1 -> 2 + 2 + 2 = 6 (done), s2 -> 4 + 4 = 8, s3 -> 8
    assert [round(t[2], 6) for t in out] == [3.0, 6.0, 8.0, 8.0] and all(t[4] == 1.0 for t in out[1:])


def test_learning_smoke_and_checkpoint():
    rng = np.random.default_rng(0)
    agent = Agent(seed=0, target_every=20)
    replay = Replay(5000, seed=0)
    for ep in range(6):
        G = nx.gnp_random_graph(int(rng.integers(8, 12)), 0.5, seed=ep)
        env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G], episode_factor=2)
        obs, buf, done = env.reset(), NStepBuffer(3, 0.95), False
        while not done:
            a = agent.act([obs], eps=0.5)[0]
            r = env.step(a)
            replay.add(buf.push(obs, a, r.reward, r.obs, r.done))
            obs, done = r.obs, r.done
    losses = [agent.learn(replay, 32) for _ in range(40)]
    assert all(np.isfinite(losses))
    buf = io.BytesIO()
    torch.save(agent.state_dict(), buf)
    buf.seek(0)
    other = Agent(seed=123)
    other.load_state_dict(torch.load(buf))
    obs = some_obs(2, seed=5)
    with torch.no_grad():
        assert torch.allclose(agent.online(collate(obs)), other.online(collate(obs)))
    G = nx.gnp_random_graph(10, 0.5, seed=99)
    res, _, _ = run_episode(SplitEnv(G, start_clusters=[frozenset([v]) for v in G]), LearnedPolicy(agent))
    assert res["k"] <= G.number_of_edges()


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
