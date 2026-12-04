"""Plug-in framework checks (N18). Run: python3 -m tests.test_problems  (or pytest)."""
import itertools

import networkx as nx
import numpy as np

import tests  # noqa: F401  (adds src/ to the path)
from tests import legacy_cevs_env as legacy
from direct_conflict_rl.env import ConflictEnv
from direct_conflict_rl.game import SPLIT
from direct_conflict_rl.mdp_search import SearchLimit, best_game_cost, brute_force_twoclub
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.problems import PROBLEMS, baseline, exact, far_pairs, make_game
from direct_conflict_rl.verify import verify_episode

ALL = ("cevs", "splitonly", "splitonly_plain", "twoclub", "twoclub_r2")


def graphs(count, seed=0, nmin=5, nmax=14):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        n = int(rng.integers(nmin, nmax + 1))
        out.append(nx.gnp_random_graph(n, float(rng.uniform(0.2, 0.6)), seed=int(rng.integers(1 << 30))))
    return out


def test_cevs_identical_to_frozen_copy():
    """Same candidates, features, observations, costs and budget behaviour as before the refactor."""
    for gi, G in enumerate(graphs(25, seed=1)):
        for bf in (1.0, 0.3):
            new, old = ConflictEnv(G, bf), legacy.ConflictEnv(G, bf)
            rng = np.random.default_rng(gi)
            while True:
                assert new.done == old.done and new.n_conflicts == old.n_conflicts
                if new.done:
                    break
                cn, co = new.candidates(), old.candidates()
                for f in ("kind", "a", "b", "dconf", "feat"):
                    assert np.array_equal(getattr(cn, f), getattr(co, f)), f
                on, oo = new.observe(), old.observe()
                for f in ("x", "edges", "glob"):
                    assert np.array_equal(on[f], oo[f]), f
                i = int(rng.integers(len(cn)))
                assert new.step(i) == old.step(i)
            assert new.ops == old.ops and new.summary() == old.summary()


def test_cevs_closed_form_equals_recount():
    for G in graphs(15, seed=2):
        env = ConflictEnv(G)
        rng = np.random.default_rng(0)
        while not env.done:
            c = env.candidates()
            S1, S2 = env.split_sides_batch(c.a[c.kind == SPLIT], c.b[c.kind == SPLIT])
            assert np.array_equal(c.dconf, env.dconf_recount(c.kind, c.a, c.b, S1, S2))
            env.step(int(rng.integers(len(c))))


def test_splitonly_closed_form_equals_recount():
    for G in graphs(15, seed=4):
        env = make_game("splitonly", G)
        rng = np.random.default_rng(0)
        while not env.done:
            c = env.candidates()
            sp = c.kind == SPLIT
            S1 = np.zeros((int(sp.sum()), env.n), dtype=bool)
            S2 = S1.copy()
            for var in np.unique(c.var[sp]):
                m = c.var[sp] == var
                S1[m], S2[m] = env.split_sides_batch(c.a[sp][m], c.b[sp][m], int(var))
            assert np.array_equal(c.dconf, env.dconf_recount(c.kind, c.a, c.b, S1, S2))
            env.step(int(rng.integers(len(c))))


def test_far_pair_counts_torch_path():
    """The torch (GPU) path of the 2-club count = the numpy path (run here on the CPU)."""
    import direct_conflict_rl.problems as P
    rng = np.random.default_rng(5)
    As = (rng.random((40, 30, 30)) < 0.12).astype(np.float32)
    As = np.triu(As, 1)
    As = As + As.transpose(0, 2, 1)
    ref = far_pairs(As).sum((1, 2)) // 2
    old = (P._FAR_DEVICE, P.GPU_MIN_WORK, P.FAR_CHUNK_BYTES)
    try:
        P._FAR_DEVICE, P.GPU_MIN_WORK = "cpu", 0
        got = P.far_pair_counts(As)
        P.FAR_CHUNK_BYTES = 24 * 30 * 30 * 7          # chunks of 7 graphs (last one shorter)
        chunked = P.far_pair_counts(As)
    finally:
        P._FAR_DEVICE, P.GPU_MIN_WORK, P.FAR_CHUNK_BYTES = old
    assert np.array_equal(np.asarray(got, dtype=np.int64), np.asarray(ref, dtype=np.int64))
    assert np.array_equal(np.asarray(chunked, dtype=np.int64), np.asarray(ref, dtype=np.int64))
    assert ref.sum() > 0


def test_dconf_matches_the_step():
    """For every problem: the change in conflicts of each candidate = the change after taking it."""
    for name in ALL:
        for G in graphs(8, seed=3, nmax=11):
            env = make_game(name, G)
            rng = np.random.default_rng(1)
            steps = 0
            while not env.done and steps < 6:
                c = env.candidates()
                for i in range(len(c)):
                    child = env.clone()
                    child.budget = 10 ** 9
                    child.step(i)
                    assert child.action_dconf == c.dconf[i], (name, c.action(i))   # the move itself (N20)
                    if name == "splitonly":
                        assert c.feat[i, 9] == c.var[i]
                env.step(int(rng.integers(len(c))))
                steps += 1


def test_conflict_counts():
    """2-club conflicts = pairs at distance exactly 3 (networkx); per-vertex counts by brute force."""
    for G in graphs(15, seed=4):
        env = make_game("twoclub", G)
        d = dict(nx.all_pairs_shortest_path_length(G))
        far = {(u, w) for u in G for w in G if u < w and d[u].get(w) == 3}
        assert env.n_conflicts == len(far)
        centre, endpoint = env.vertex_conflicts()
        for v in G:
            assert endpoint[v] == sum(v in p for p in far)
            inner = sum(1 for u, w in far if v not in (u, w)
                        and d[u].get(v, 9) + d[v].get(w, 9) == 3)
            assert centre[v] == inner, (v, centre[v], inner)
        A = nx.to_numpy_array(G, nodelist=sorted(G), dtype=np.float32)
        assert int(far_pairs(A[None])[0].sum()) // 2 == len(far)


def test_operations_respect_the_plugin():
    for G in graphs(10, seed=5):
        for name, allowed in (("splitonly", {2}), ("twoclub", {1, 2})):
            env = make_game(name, G)
            while not env.done:
                assert set(np.unique(env.candidates().kind)) <= allowed
                env.step(0)


def test_target_graphs_need_nothing():
    cliques = nx.disjoint_union_all([nx.complete_graph(k) for k in (1, 3, 4)])
    star = nx.star_graph(5)                         # a 2-club, not a clique
    for name in ALL:
        assert make_game(name, cliques).done
    assert make_game("twoclub", star).done
    e = make_game("splitonly", star)                # every edge in no triangle: solved by the
    assert e.done and e.k == 4 and e.t == 0          # safe reduction alone, at the optimum (N20)
    assert not make_game("splitonly_plain", star).done


def test_every_episode_is_valid():
    """Random and greedy play, with and without the budget rule firing, for every problem."""
    for name in ALL:
        for gi, G in enumerate(graphs(12, seed=6)):
            for bf in (1.0, 0.2):
                for pol in (RandomPolicy(seed=gi), GreedyPolicy(), GreedyPolicy(seed=gi)):
                    env = make_game(name, G, bf)
                    ret = run_episode(env, pol)
                    assert ret == -(env.k - env.k_start)       # forced before the first move: no reward
                    verify_episode(G, env)


def test_inclusive_split_keeps_shared_neighbours():
    """Two triangles sharing v and an edge x-y across: x stays with both copies."""
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4), (2, 3)])
    env = make_game("splitonly", G)
    S1, S2 = env.split_sides_batch(np.array([0]), np.array([1]), 1)
    assert set(np.flatnonzero(S1[0])) == {1, 2} and set(np.flatnonzero(S2[0])) == {2, 3, 4}
    S1, S2 = env.split_sides_batch(np.array([0]), np.array([1]), 0)       # exclusive rule
    assert set(np.flatnonzero(S1[0])) == {1, 2} and set(np.flatnonzero(S2[0])) == {3, 4}
    acts = env.candidates().actions()
    assert ("split", 0, 1) in acts and ("split", 0, 1, 1) in acts


def test_split_only_completeness_tiny():
    """Best play of the split-only game = clique-ILP optimum on small graphs."""
    compared = 0
    for G in graphs(12, seed=7, nmin=4, nmax=7):
        k, proven = exact("splitonly", G, seconds=10)
        try:
            best, _ = best_game_cost(G, max_depth=6, max_seconds=20, game=PROBLEMS["splitonly"])
        except SearchLimit:
            continue
        assert proven and best is not None and best >= k
        assert best == k, f"game {best} > optimum {k}: {sorted(G.edges())}"
        compared += 1
    assert compared >= 8, f"only {compared} graphs compared"


def test_twoclub_completeness_tiny():
    """Best play of the 2-club game vs the unrestricted brute force (small graphs)."""
    worse = compared = 0
    for G in graphs(10, seed=8, nmin=4, nmax=6):
        try:
            k = brute_force_twoclub(G, max_depth=5, max_seconds=20)
            best, _ = best_game_cost(G, max_depth=5, max_seconds=20, game=PROBLEMS["twoclub"])
        except SearchLimit:
            continue
        if k is None or best is None:
            continue
        assert best >= k
        worse += best > k
        compared += 1
    assert compared >= 5, f"only {compared} graphs compared"
    assert worse == 0, f"{worse} of {compared} graphs where the 2-club game is above the optimum"


def test_baselines_run():
    G = graphs(1, seed=9, nmin=12, nmax=12)[0]
    for name in ("cevs", "splitonly", "twoclub"):
        assert baseline(name, G) >= 0


def test_one_network_plays_every_problem():
    """The same (untrained) agent plays all three problems and learns from their transitions."""
    from direct_conflict_rl.dqn import Agent, NStepBuffer, Replay, play_batch
    from direct_conflict_rl.model import compact
    agent = Agent("cpu", hidden=16, rounds=2, seed=0)
    replay = Replay(1000, 0)
    for name in ("cevs", "splitonly", "twoclub"):
        envs = play_batch(agent, [make_game(name, G) for G in graphs(4, seed=10, nmax=10)])
        for G, e in zip(graphs(4, seed=10, nmax=10), envs):
            verify_episode(G, e)
        env = make_game(name, graphs(1, seed=12, nmin=10, nmax=10)[0])
        buf = NStepBuffer(3, 1.0)
        while not env.done:
            obs = compact(env.observe())
            a = agent.act([obs], eps=0.5)[0]
            r, done = env.step(a)
            replay.add(buf.push(obs, a, r / env.m0, None if done else compact(env.observe()), done))
    assert len(replay) > 8
    assert np.isfinite(agent.learn(replay.sample(8)))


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
