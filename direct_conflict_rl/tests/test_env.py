"""Checkpoint M0: the game is correct. Run: python3 -m tests.test_env  (or pytest).
Pure Python + numpy + networkx, a few seconds."""
import itertools
import random

import networkx as nx
import numpy as np

import tests  # noqa: F401  (adds src/ to the path)
from direct_conflict_rl.env import ADD, DEL, SPLIT, N_CAND_FEATURES, N_GLOBAL, N_NODE_FEATURES, ConflictEnv
from direct_conflict_rl.mdp_search import best_game_cost
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.replay import family_cost, replay, verify_episode


def slow_conflicts(adj):
    return sum(1 for v in adj for u, w in itertools.combinations(sorted(adj[v]), 2) if w not in adj[u])


def random_graphs(count, seed=0, nmin=5, nmax=14):
    rng = random.Random(seed)
    for g in range(count):
        yield nx.gnp_random_graph(rng.randint(nmin, nmax), rng.choice([0.2, 0.35, 0.5, 0.7]), seed=1000 * seed + g)


def test_p3_candidates():
    env = ConflictEnv(nx.path_graph(3))
    assert not env.done and env.n_conflicts == 1 and env.budget == 2
    assert sorted(env.candidates().actions()) == [
        ("add", 0, 2), ("del", 0, 1), ("del", 1, 2), ("split", 1, 0), ("split", 1, 2)]
    for action in env.candidates().actions():
        e = env.clone()
        reward, done = e.step(action)
        assert reward == -1.0 and done and e.k == 1 and not e.truncated
        verify_episode(nx.path_graph(3), e)
    assert env.k == 0 and not env.done                    # clones do not touch the parent


def test_cluster_graphs_need_nothing():
    for G in (nx.complete_graph(4), nx.empty_graph(5), nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(2))):
        env = ConflictEnv(G)
        assert env.done and env.k == 0 and len(env.candidates()) == 0
        verify_episode(G, env)


def test_split_follows_the_anchor():
    # 0 is adjacent to 1, 2, 3; edge 1-2; 3 is alone. split(0, anchor 1): the
    # first copy keeps N[1] & N(0) = {1, 2}; the new copy gets {3}.
    G = nx.Graph([(0, 1), (0, 2), (0, 3), (1, 2)])
    env = ConflictEnv(G)
    env.step(("split", 0, 1))
    assert env.adjacency() == {0: {1, 2}, 1: {0, 2}, 2: {0, 1}, 3: {4}, 4: {3}}
    assert env.done and int(env.origin[4]) == 0
    assert sorted(map(sorted, env.clusters())) == [[0, 1, 2], [0, 3]]
    assert verify_episode(G, env) and env.k == 1 == family_cost(G, env.clusters())


def test_locks_and_copies_apart():
    env = ConflictEnv(nx.path_graph(4))                   # 0-1-2-3
    env.step(("add", 0, 2))
    acts = env.candidates().actions()
    assert ("del", 2, 3) in acts and ("del", 0, 2) not in acts   # an added pair is never deleted [N6]
    env = ConflictEnv(nx.path_graph(4))
    env.step(("del", 1, 2))
    assert env.done                                       # two K2
    # paw: triangle 0, 1, 2 and 3 hanging on 0. After del(0, 1) the pair still
    # has the common neighbour 2, but a deleted pair is never re-added [N6]
    env = ConflictEnv(nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3)]))
    assert ("del", 0, 1) in env.candidates().actions()
    env.step(("del", 0, 1))
    assert ("add", 0, 1) not in env.candidates().actions()
    # copies apart [N7]: C4 0-1-3-2-0. split(0, anchor 1) gives the path
    # 0-1-3-2-4 with 4 a copy of 0. add(3, 4) is legal until 3 gets the other
    # copy as a neighbour.
    env = ConflictEnv(nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3)]), budget_factor=9)
    env.step(("split", 0, 1))
    assert env.adjacency() == {0: {1}, 1: {0, 3}, 2: {3, 4}, 3: {1, 2}, 4: {2}}
    assert ("add", 3, 4) in env.candidates().actions()
    env.step(("add", 0, 3))
    assert ("add", 3, 4) not in env.candidates().actions()


def test_every_step_matches_slow_recount():
    """Conflict count, the predicted change (dconf) of the chosen operation,
    invariants and the legality of every candidate, on random play."""
    for g, G in enumerate(random_graphs(30)):
        env = ConflictEnv(G)
        policy = RandomPolicy(seed=g)
        while not env.done:
            adj = env.adjacency()
            assert slow_conflicts(adj) == env.n_conflicts
            c = env.candidates()
            assert len(c) > 0, "conflicts left but no candidate"
            assert (c.kind == SPLIT).any(), "a split must always be possible"
            obs = env.observe()
            assert obs["x"].shape == (env.n, N_NODE_FEATURES) and obs["glob"].shape == (N_GLOBAL,)
            assert c.feat.shape == (len(c), N_CAND_FEATURES) and np.isfinite(c.feat).all()
            if env.t < 3 and g < 12:                       # every candidate is legal for the checker
                for i in range(len(c)):
                    replay(G, env.ops + [_as_op(env, c, i)], check=True)
            i = policy.act(env)
            before, predicted = env.n_conflicts, int(c.dconf[i])
            env.step(i)
            if not env.truncated:
                assert env.n_conflicts - before == predicted, (g, c.action(i))
            A = env.A[:env.n, :env.n]
            assert (A == A.T).all() and not A.diagonal().any()
        verify_episode(G, env)


def _as_op(env, c, i):
    kind, a, b = c.action(i)
    return ("split", a, b, env.n) if kind == "split" else (kind, a, b)


def test_all_candidate_changes_match():
    """dconf of every candidate (not only the chosen one) equals the real change."""
    for G in random_graphs(8, seed=3, nmax=10):
        env = ConflictEnv(G, budget_factor=100)
        policy = RandomPolicy(seed=1)
        for _ in range(4):
            if env.done:
                break
            c = env.candidates()
            for i in range(len(c)):
                e = env.clone()
                e.step(i)
                assert e.n_conflicts - env.n_conflicts == int(c.dconf[i]), c.action(i)
            env.step(policy.act(env))


def test_budget_rule():
    """With a tiny budget the episode is cut, the rest is dissolved, and the
    result is still a valid solution whose cost counts the forced deletions."""
    for g, G in enumerate(random_graphs(15, seed=5, nmin=8)):
        env = ConflictEnv(G, budget_factor=0.1)
        total = run_episode(env, RandomPolicy(seed=g))
        assert total == -env.k and env.t <= env.budget
        verify_episode(G, env)
    G = nx.gnp_random_graph(12, 0.5, seed=1)
    env = ConflictEnv(G, budget_factor=0.05)
    run_episode(env, RandomPolicy(seed=0))
    assert env.truncated and env.n_forced > 0


def test_return_equals_cost_for_all_players():
    for g, G in enumerate(random_graphs(20, seed=7)):
        for policy in (RandomPolicy(seed=g), GreedyPolicy(), GreedyPolicy(seed=g)):
            env = ConflictEnv(G)
            assert run_episode(env, policy) == -env.k
            verify_episode(G, env)


def test_key_ignores_copy_names():
    # split the centre of a star two ways that differ only in which copy is "new"
    G = nx.star_graph(2)                                   # 0 - 1, 0 - 2
    a, b = ConflictEnv(G, budget_factor=9), ConflictEnv(G, budget_factor=9)
    a.step(("split", 0, 1))
    b.step(("split", 0, 2))
    assert a.key() == b.key()
    c = ConflictEnv(G, budget_factor=9)
    c.step(("del", 0, 1))
    assert c.key() != a.key()


def test_best_play_on_known_graphs():
    """Optimal CEVS costs known by hand: P3 = 1, C4 = 2, star with 3 leaves = 2,
    two triangles sharing a vertex = 1 (one split)."""
    bowtie = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)])
    for G, want in ((nx.path_graph(3), 1), (nx.cycle_graph(4), 2), (nx.star_graph(3), 2), (bowtie, 1)):
        cost, ops = best_game_cost(G, max_depth=want + 1)
        assert cost == want, (G.edges(), cost)
        replay(G, ops, check=True)


if __name__ == "__main__":
    tests_ = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests_:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests_)} tests passed")
