"""Checkpoint P3-M0: the 2-club game is correct [D57].
Run: python3 -m tests.test_twoclub_env  (or pytest)."""
import copy
import random

import networkx as nx

from src.core import check_legal, from_nx
from src.heuristics.twoclub import is_two_club_graph, two_club_cevs
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy, run_episode
from src.rl.runners import play_steps, play_time
from src.rl.twoclub import TwoClubProblem, TwoClubState, twoclub_moves

P = TwoClubProblem()


def graphs(k=30, seed=0):
    rng = random.Random(seed)
    for g in range(k):
        kind = g % 3
        n = rng.randint(6, 18)
        if kind == 0:
            G = nx.gnp_random_graph(n, rng.choice([0.15, 0.3, 0.5]), seed=seed * 100 + g)
        elif kind == 1:
            G = nx.barabasi_albert_graph(n, rng.randint(1, 3), seed=seed * 100 + g)
        else:
            G = nx.watts_strogatz_graph(n, 4, 0.3, seed=seed * 100 + g)
        yield G


def check_solution(G, family, k):
    """The family is valid, its certificate is legal, uses only deletions and
    splits, has exactly k operations and ends in a disjoint union of 2-clubs."""
    assert P.full_cost(G, family) == k
    ops = P.certificate(G, family)
    assert len(ops) == k and all(op[0] in ("del", "split") for op in ops)
    adj, origin = check_legal(from_nx(G), ops, strict=False)
    assert is_two_club_graph(adj) and set(origin.values()) == set(G.nodes())


def check_invariants(G, st):
    for cid, S in st.cl.items():
        assert len(S) >= 2
        for x in S:
            for y in G[x]:
                if y in S:
                    assert (min(x, y), max(x, y)) in st.owner      # shared edges are owned
    for v in range(st.n):
        for u in range(st.n):
            assert st.C[v][u] == (len(st.mem[v] & st.mem[u]) if u != v else 0)
    assert st.cost == P.full_cost(G, st.family())                 # incremental == full


def test_start_matches_2ccedvs():
    for G in graphs(30, seed=1):
        res = two_club_cevs(G)
        fam = P.start(G)
        k = P.full_cost(G, fam)
        assert k <= res.k                                        # dropped isolated copies only
        check_solution(G, fam, k)


def test_known_answers():
    for G in [nx.star_graph(5), nx.cycle_graph(5), nx.complete_graph(5)]:
        assert P.full_cost(G, P.start(G)) == 0
    G = nx.path_graph(4)
    st = TwoClubState(G, P.start(G))
    assert st.cost == 1
    # an invalid family is refused: P4 as one cluster has diameter 3
    try:
        P.full_cost(G, [(frozenset(range(4)), frozenset(G.edges()))])
        raise AssertionError("P4 accepted as a 2-club")
    except AssertionError as e:
        assert "not a 2-club" in str(e)


def test_every_listed_move_is_valid_and_its_delta_exact():
    rng = random.Random(2)
    for G in graphs(15, seed=2):
        st = TwoClubState(G, P.start(G))
        for _ in range(3 * G.number_of_nodes()):
            v = rng.randrange(st.n)
            moves = twoclub_moves(st, v)
            for mv, d in moves:
                trial = copy.deepcopy(st)
                before = trial.cost
                trial.apply(mv)
                assert trial.cost == before + d, (mv, d)
                check_invariants(G, trial)
            if moves:
                st.apply(rng.choice(moves)[0])


def test_game_costs_match_full_recount():
    for g, G in enumerate(graphs(20, seed=3)):
        env = SplitEnv(G, problem="twoclub", seed=g)
        obs = env.reset()
        pol = RandomPolicy(seed=g)
        best_seen = env.st.cost
        for _ in range(env.T):
            r = env.step(pol.act(obs))
            obs = r.obs
            check_invariants(G, env.st)
            best_seen = min(best_seen, env.st.cost)
            assert env.best == best_seen
        res = env.result()
        assert res["k"] <= res["k_episode"]
        check_solution(G, res["clusters"], res["k"])


def test_incremental_move_lists_equal_full_recompute():
    """D58: after every step the cached move lists equal a full recompute."""
    canon = lambda ms: sorted((str(m), d) for m, d in ms)
    for g, G in enumerate(graphs(15, seed=5)):
        env = SplitEnv(G, problem="twoclub", seed=g)
        obs = env.reset()
        pol = RandomPolicy(seed=g) if g % 2 else GreedyPolicy(seed=g)
        for _ in range(env.T):
            obs = env.step(pol.act(obs)).obs
            cached = env._moves()
            for v in range(env.n):
                assert canon(cached[v]) == canon(twoclub_moves(env.st, v)), (g, v)


def test_greedy_never_worse_than_start_and_runners_work():
    for g, G in enumerate(graphs(12, seed=4)):
        start = P.start(G)
        k0 = P.full_cost(G, start)
        res, _, _ = run_episode(SplitEnv(G, problem="twoclub", start_clusters=start, seed=g), GreedyPolicy(seed=g))
        assert res["k"] <= k0
        check_solution(G, res["clusters"], res["k"])
        k, fam, _ = play_steps(G, GreedyPolicy(seed=g), start, problem="twoclub")
        check_solution(G, fam, k)
        k, fam, games, _ = play_time(G, lambda i: GreedyPolicy(seed=i), start, 0.3, problem="twoclub")
        assert k <= k0 and games >= 1
        check_solution(G, fam, k)


def test_cevs_game_unchanged():
    """The plug-in refactor keeps the CEVS game identical (same costs every step)."""
    from src.exact.ilp import cevs_cost
    G = nx.gnp_random_graph(14, 0.4, seed=7)
    env = SplitEnv(G, seed=0)
    obs = env.reset()
    pol = RandomPolicy(seed=0)
    for _ in range(env.T):
        obs = env.step(pol.act(obs)).obs
        assert env.st.cost == cevs_cost(G, env.st.family())


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
