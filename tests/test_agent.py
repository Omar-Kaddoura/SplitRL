"""Network and DQN checks (needs torch). Run: python3 -m tests.test_agent  (or pytest)."""
import networkx as nx
import numpy as np
import torch

import tests  # noqa: F401  (adds src/ to the path)
from direct_conflict_rl.dqn import Agent, NStepBuffer, Replay, play_batch
from direct_conflict_rl.env import ConflictEnv
from direct_conflict_rl.model import QNet, collate, compact, seg_argmax
from direct_conflict_rl.replay import verify_episode


def obs_of(G, steps=0, seed=0):
    env = ConflictEnv(G)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        if env.done:
            break
        env.step(int(rng.integers(len(env.candidates()))))
    return env, compact(env.observe())


def test_batch_equals_single():
    """No information leaks between graphs of one batch."""
    torch.manual_seed(0)
    net = QNet(32, 3).eval()
    obs = [obs_of(nx.gnp_random_graph(n, 0.4, seed=n), steps=n % 3)[1] for n in (8, 11, 13)]
    with torch.no_grad():
        together = net(collate(obs))
        apart = torch.cat([net(collate([o])) for o in obs])
    assert torch.allclose(together, apart, atol=1e-5)
    assert together.shape[0] == sum(len(o["kind"]) for o in obs)


def test_relabelling_does_not_change_q():
    """The network sees no vertex ids: relabelled graph -> same multiset of Q-values."""
    torch.manual_seed(0)
    net = QNet(32, 3).eval()
    G = nx.gnp_random_graph(12, 0.45, seed=3)
    perm = np.random.default_rng(1).permutation(12)
    H = nx.relabel_nodes(G, {v: int(perm[v]) for v in G})
    with torch.no_grad():
        q1 = net(collate([obs_of(G)[1]])).sort().values
        q2 = net(collate([obs_of(H)[1]])).sort().values
    assert torch.allclose(q1, q2, atol=1e-5)


def test_seg_argmax():
    rng = np.random.default_rng(0)
    for _ in range(50):
        sizes = rng.integers(1, 6, size=rng.integers(1, 5))
        q = torch.as_tensor(rng.integers(0, 4, size=sizes.sum()).astype(np.float32))
        idx = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes))
        got = seg_argmax(q, idx, len(sizes)).tolist()
        start = 0
        for s, g in zip(sizes, got):
            seg = q[start:start + s]
            assert g == start + int(torch.argmax(seg)), (q, sizes, got)   # torch: first max
            start += s


def test_nstep_returns():
    buf = NStepBuffer(3, 1.0)
    out = []
    for t in range(5):
        out += buf.push(f"s{t}", t, -1.0, None if t == 4 else f"s{t + 1}", t == 4)
    assert [(o[0], o[2], o[3], o[4]) for o in out] == [
        ("s0", -3.0, "s3", 0.0), ("s1", -3.0, "s4", 0.0), ("s2", -3.0, None, 1.0),
        ("s3", -2.0, None, 1.0), ("s4", -1.0, None, 1.0)]


def test_learning_fits_terminal_targets():
    """On a fixed batch of last steps (target = reward), the loss goes to ~0.
    The target depends only on the operation type, so symmetric candidates
    (which must get equal Q-values) never have different targets."""
    agent = Agent("cpu", 32, 2, lr=1e-3, seed=0)
    batch = []
    for n in (6, 7, 8, 9):
        _, o = obs_of(nx.path_graph(n))
        for a in range(len(o["kind"])):
            batch.append((o, a, -0.1 * (int(o["kind"][a]) + 1), None, 1.0, 1.0))
    first = agent.learn(batch)
    for _ in range(400):
        last = agent.learn(batch)
    assert last < 0.05 * first and last < 1e-3, (first, last)


def test_act_and_play_batch_give_valid_episodes():
    agent = Agent("cpu", 32, 2, seed=0)
    graphs = [nx.gnp_random_graph(10, 0.5, seed=s) for s in range(4)] + [nx.path_graph(5)]
    envs = play_batch(agent, [ConflictEnv(G) for G in graphs])
    for G, e in zip(graphs, envs):
        verify_episode(G, e)
    envs = play_batch(agent, [ConflictEnv(G) for G in graphs], eps=0.5)
    for G, e in zip(graphs, envs):
        verify_episode(G, e)


def test_sampling_at_test_time():
    """N20: temperature sampling gives valid moves and episodes; a tiny temperature is the greedy move."""
    agent = Agent("cpu", 32, 2, seed=0)
    graphs = [nx.gnp_random_graph(10, 0.5, seed=s) for s in range(4)]
    obs = [compact(ConflictEnv(G).observe()) for G in graphs]
    greedy = agent.act(obs)
    assert agent.act(obs, temps=[1e-9] * len(obs)) == greedy
    picks = {tuple(agent.act(obs, temps=[10.0] * len(obs))) for _ in range(20)}
    assert len(picks) > 1                                      # it does sample
    for acts in picks:
        assert all(0 <= a < len(o["kind"]) for a, o in zip(acts, obs))
    envs = play_batch(agent, [ConflictEnv(G) for G in graphs], temp=0.5)
    for G, e in zip(graphs, envs):
        verify_episode(G, e)


def test_training_step_with_live_transitions_and_checkpoint():
    agent = Agent("cpu", 32, 2, seed=0, target_every=5)
    replay, buf = Replay(1000), NStepBuffer(3, 1.0)
    env = ConflictEnv(nx.gnp_random_graph(10, 0.5, seed=1))
    obs = compact(env.observe())
    while not env.done:
        a = agent.act([obs], eps=0.3)[0]
        _, done = env.step(a)
        nxt = None if done else compact(env.observe())
        replay.add(buf.push(obs, a, -1.0 / env.m0, nxt, done))
        obs = nxt
    for _ in range(10):
        assert np.isfinite(agent.learn(replay.sample(min(8, len(replay)))))
    other = Agent("cpu", 32, 2, seed=5)
    other.load_state_dict(agent.state_dict())
    o = compact(ConflictEnv(nx.cycle_graph(6)).observe())
    with torch.no_grad():
        assert torch.equal(agent.online(collate([o])), other.online(collate([o])))


if __name__ == "__main__":
    tests_ = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests_:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests_)} tests passed")
