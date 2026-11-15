"""Tests for the reuse option of the learned player (Step 3, D54). Needs PyTorch.
Run: python3 -m tests.test_reuse  (or pytest)."""
import networkx as nx

from src.rl.dqn import Agent, LearnedPolicy
from src.rl.env import SplitEnv


def game(G, policy):
    env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G], seed=0)
    obs, done, acts = env.reset(), False, []
    while not done:
        a = policy.act(obs)
        assert obs["mask"][a] or not obs["mask"].any()        # only actions with a move
        acts.append(a)
        r = env.step(a)
        obs, done = r.obs, r.done
    return acts


def test_reuse1_is_the_original_player():
    G = nx.gnp_random_graph(14, 0.4, seed=3)
    ag = Agent(seed=0)
    old = game(G, LearnedPolicy(ag))
    new = game(G, LearnedPolicy(ag, reuse=1))
    assert old == new


def test_reuse_first_action_is_argmax_and_calls_fewer():
    G = nx.gnp_random_graph(14, 0.4, seed=4)
    ag = Agent(seed=0)
    env = SplitEnv(G, start_clusters=[frozenset([v]) for v in G], seed=0)
    obs = env.reset()
    assert LearnedPolicy(ag, reuse=4).act(obs) == ag.act([obs], 0.0)[0]
    calls = []
    rank = ag.rank
    ag.rank = lambda o, k: calls.append(1) or rank(o, k)
    acts = game(G, LearnedPolicy(ag, reuse=4))
    assert len(calls) < len(acts)


if __name__ == "__main__":
    test_reuse1_is_the_original_player()
    test_reuse_first_action_is_argmax_and_calls_fewer()
    print("ok")
