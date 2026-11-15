"""Checkpoint P3s-M0: the split-only game is correct [D60].
Run: python3 -m tests.test_splitonly_env  (or pytest)."""
import copy
import random

import networkx as nx

from src.cluster_vertex_splitting import exact
from src.core import is_cluster_graph
from src.heuristics.clique_cover import best_of_n, cover_cost, greedy_cover, prune
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy, run_episode
from src.rl.runners import play_steps, play_time
from src.rl.splitonly import SplitOnlyProblem, SplitOnlyState, replay_inclusive, splitonly_moves

P = SplitOnlyProblem()


def graphs(k=30, seed=0):
    rng = random.Random(seed)
    for g in range(k):
        n = rng.randint(6, 16)
        kind = g % 3
        if kind == 0:
            G = nx.gnp_random_graph(n, rng.choice([0.3, 0.5, 0.7]), seed=seed * 100 + g)
        elif kind == 1:
            G = nx.watts_strogatz_graph(n, 4, 0.3, seed=seed * 100 + g)
        else:
            G = nx.barabasi_albert_graph(n, rng.randint(1, 3), seed=seed * 100 + g)
        yield G


def check_solution(G, family, k):
    """Feasible cover of cost k; its inclusive splits (exactly k) give a cluster graph."""
    assert cover_cost(G, family) == k
    ops = P.certificate(G, family)
    assert len(ops) == k
    adj, origin = replay_inclusive({v: set(G[v]) for v in G}, ops)
    assert is_cluster_graph(adj) and set(origin.values()) == set(G.nodes())


def check_invariants(G, st):
    for v in range(st.n):
        for u in range(st.n):
            assert st.C[v][u] == (len(st.mem[v] & st.mem[u]) if u != v else 0)
    assert st.cost == cover_cost(G, st.family())                 # incremental == full (and feasible)


def test_known_answers():
    for G, want in [(nx.path_graph(3), 1), (nx.complete_graph(4), 0), (nx.star_graph(3), 2), (nx.cycle_graph(4), 4)]:
        assert exact(G) == want
        fam = greedy_cover(G)
        assert cover_cost(G, fam) == want                         # greedy is optimal on these
        check_solution(G, fam, want)


def test_heuristics_feasible_and_not_below_optimum():
    for G in graphs(15, seed=1):
        if G.number_of_nodes() > 12:
            continue
        opt = exact(G)
        k = cover_cost(G, greedy_cover(G))
        kb, cov = best_of_n(G, 0.05, seed=0)
        assert opt is None or opt <= min(k, kb)
        check_solution(G, cov, kb)
        assert cover_cost(G, prune(G, cov)) <= kb


def test_every_listed_move_is_feasible_and_its_delta_exact():
    rng = random.Random(2)
    for G in graphs(15, seed=2):
        st = SplitOnlyState(G, P.start(G))
        for _ in range(3 * G.number_of_nodes()):
            v = rng.randrange(st.n)
            moves = splitonly_moves(st, v)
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
        env = SplitEnv(G, problem="splitonly", seed=g)
        obs = env.reset()
        pol = RandomPolicy(seed=g)
        best_seen = env.st.cost
        for _ in range(env.T):
            obs = env.step(pol.act(obs)).obs
            check_invariants(G, env.st)
            best_seen = min(best_seen, env.st.cost)
            assert env.best == best_seen
        res = env.result()
        assert res["k"] <= res["k_episode"]
        check_solution(G, res["clusters"], res["k"])


def test_incremental_move_lists_equal_full_recompute():
    canon = lambda ms: sorted((str(m), d) for m, d in ms)
    for g, G in enumerate(graphs(15, seed=5)):
        env = SplitEnv(G, problem="splitonly", seed=g)
        obs = env.reset()
        pol = RandomPolicy(seed=g) if g % 2 else GreedyPolicy(seed=g)
        for _ in range(env.T):
            obs = env.step(pol.act(obs)).obs
            cached = env._moves()
            for v in range(env.n):
                assert canon(cached[v]) == canon(splitonly_moves(env.st, v)), (g, v)


def test_greedy_game_never_worse_than_start_and_runners_work():
    for g, G in enumerate(graphs(12, seed=4)):
        start = P.start(G)
        k0 = cover_cost(G, start)
        res, _, _ = run_episode(SplitEnv(G, problem="splitonly", start_clusters=start, seed=g), GreedyPolicy(seed=g))
        assert res["k"] <= k0
        check_solution(G, res["clusters"], res["k"])
        k, fam, _ = play_steps(G, GreedyPolicy(seed=g), start, problem="splitonly")
        check_solution(G, fam, k)
        k, fam, games, _ = play_time(G, lambda i: GreedyPolicy(seed=i), start, 0.3, problem="splitonly")
        assert k <= k0 and games >= 1
        check_solution(G, fam, k)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
