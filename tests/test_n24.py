"""N24 checks: the short move list (cevs_top) and the rollout labels.
Run: python3 -m tests.test_n24  (or pytest)."""
import networkx as nx
import numpy as np

import tests  # noqa: F401  (adds src/ to the path)
from direct_conflict_rl.api import centred_loss, rollout_costs
from direct_conflict_rl.dqn import Agent, play_batch
from direct_conflict_rl.model import collate, compact
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.problems import make_game
from direct_conflict_rl.verify import verify_episode


def graphs(count, seed=0, nmin=6, nmax=22):
    rng = np.random.default_rng(seed)
    return [nx.gnp_random_graph(int(rng.integers(nmin, nmax + 1)), float(rng.uniform(0.2, 0.7)),
                                seed=int(rng.integers(1 << 30))) for _ in range(count)]


def test_greedy_plays_the_same_on_the_short_list():
    for G in graphs(25, seed=3):
        a, b = make_game("cevs", G), make_game("cevs_top", G)
        run_episode(a, GreedyPolicy())
        run_episode(b, GreedyPolicy())
        assert a.ops == b.ops and a.k == b.k


def test_short_list_is_a_subset_with_the_best_moves():
    for G in graphs(15, seed=4):
        e = make_game("cevs_top", G)
        rng = np.random.default_rng(0)
        while not e.done:
            full = set(e.__class__.__mro__[1].candidates(e).actions())
            c = e.candidates()
            short = c.actions()
            assert set(short) <= full and len(short) <= 3 * e.TOP and len(short) >= 1
            assert c.dconf.min() == e.__class__.__mro__[1].candidates(e).dconf.min()
            e._top = None                                  # recomputed from the cached full list
            e.step(int(rng.integers(len(c))))


def test_every_short_list_episode_is_valid():
    for i, G in enumerate(graphs(20, seed=5)):
        e = make_game("cevs_top", G)
        run_episode(e, RandomPolicy(seed=i))
        assert verify_episode(G, e)


def test_rollout_costs_of_the_greedy_move_equal_the_greedy_game():
    for G in graphs(10, seed=6):
        e = make_game("cevs_top", G)
        if e.done:
            continue
        c = e.candidates()
        costs = rollout_costs(e)
        first = int(np.flatnonzero(c.dconf == c.dconf.min())[0])
        g = make_game("cevs_top", G)
        run_episode(g, GreedyPolicy())
        assert costs[first] == g.k - e.k
        assert len(costs) == len(c) and costs.min() >= 1


def test_centred_loss_runs_and_learner_plays():
    agent = Agent("cpu", 16, 2, seed=0)
    obs, costs, ms = [], [], []
    for G in graphs(6, seed=7, nmin=8, nmax=14):
        e = make_game("cevs_top", G)
        if e.done:
            continue
        obs.append(compact(e.observe()))
        costs.append(rollout_costs(e))
        ms.append(e.m0)
    g = collate(obs)
    loss = centred_loss(agent.online(g), g, costs, ms)
    loss.backward()
    assert np.isfinite(loss.item())
    envs = play_batch(agent, [make_game("cevs_top", G) for G in graphs(4, seed=8)], temp=0.5)
    for G, e in zip(graphs(4, seed=8), envs):
        assert verify_episode(G, e)


def test_huge_margin_plays_the_base_game():
    from direct_conflict_rl.api import play
    from direct_conflict_rl.policies import BiasedGreedyPolicy
    agent = Agent("cpu", 16, 2, seed=1)
    gs = graphs(6, seed=9)
    for bias in ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.05)):
        envs = play(agent, [make_game("cevs_top", G) for G in gs], delta=1e9, bias=bias)
        for G, e in zip(gs, envs):
            g = make_game("cevs", G)                               # full move list
            run_episode(g, BiasedGreedyPolicy(bias))
            assert e.ops == g.ops
    envs = play(agent, [make_game("cevs_top", G) for G in gs], temps=[1.0] * len(gs), delta=0.5, bias=(0.1, 0, 0))
    for G, e in zip(gs, envs):
        assert verify_episode(G, e)


def test_parallel_rollout_labels_are_the_cheaper_finish():
    from direct_conflict_rl.policies import BiasedGreedyPolicy
    for G in graphs(8, seed=11, nmin=10, nmax=18):
        e = make_game("cevs_top", G)
        if e.done:
            continue
        one = rollout_costs(e, (0.1, 0, 0))
        two = rollout_costs(e, (0.1, 0, 0), extra=((0, 0, 0),))
        greedy_only = rollout_costs(e, (0, 0, 0))
        assert (two <= one).all() and (two == np.minimum(one, greedy_only)).all()


def test_unbiased_base_is_the_in_game_greedy():
    from direct_conflict_rl.policies import BiasedGreedyPolicy
    for G in graphs(15, seed=10):
        a, b = make_game("cevs", G), make_game("cevs", G)
        run_episode(a, GreedyPolicy())
        run_episode(b, BiasedGreedyPolicy((0, 0, 0)))
        assert a.ops == b.ops


if __name__ == "__main__":
    import sys
    import time
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    failed = 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            print(f"ok {n} ({time.perf_counter() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(e).__name__}: {e}")
    print("all", len(names), "tests passed" if not failed else f"tests run, {failed} FAILED")
    sys.exit(1 if failed else 0)
