"""Checkpoint M0 for the new plug-ins (decision N18): is each game right?

For split-only and 2-club, on tiny random graphs (4-7 vertices; ER, BA, WS,
planted), compare the best possible play of the game (BFS over its states,
mdp_search.best_game_cost) with the exact optimum:
  split-only  clique ILP (reused/exact/clique_ilp.py)
  2-club      brute force over ALL deletions and ALL exclusive splits
Every random and greedy episode on these graphs (and on 10-15 vertex graphs,
with the budget rule firing too) is checked by verify.verify_episode.

Pass (as N15 for CEVS): best play = optimum on every graph checked (none
below it); every episode valid. Output: results/m0_plugins.csv (one row per
problem and graph), summary in the log.
Run: python3 -u -m experiments.m0_plugins [--graphs 150]
"""
import argparse
import time

import networkx as nx
import numpy as np

from experiments import ROOT, append_row, log
from direct_conflict_rl.mdp_search import SearchLimit, best_game_cost, brute_force_twoclub
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.problems import PROBLEMS, exact, make_game
from direct_conflict_rl.reused.generators import make
from direct_conflict_rl.verify import verify_episode


def tiny_graphs(count, seed, nmin, nmax):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.integers(nmin, nmax + 1))
        fam = ["er", "ba", "ws", "planted"][len(out) % 4]
        s = int(rng.integers(1 << 30))
        if fam == "er":
            G = make("er", s, n=n, p=float(rng.uniform(0.25, 0.7))).graph
        elif fam == "ba":
            G = make("ba", s, n=n, m=int(rng.integers(1, 3))).graph
        elif fam == "ws":
            G = make("ws", s, n=n, k=int(rng.choice([2, 4])), p=float(rng.uniform(0.1, 0.4))).graph
        else:
            G = make("planted", s, n=n, smin=2, smax=4, overlap=0.3, om=2, p_del=0.1, p_add=0.1).graph
        out.append((fam, G))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=150)
    ap.add_argument("--seconds", type=float, default=60, help="limit per search")
    ap.add_argument("--out", default="m0_plugins.csv", help="results/<out>")
    ap.add_argument("--problems", default="splitonly,twoclub")
    args = ap.parse_args()
    out = ROOT / "results" / args.out
    out.unlink(missing_ok=True)
    graphs = tiny_graphs(args.graphs, 500, 4, 7)
    for problem in args.problems.split(","):
        stats = {"checked": 0, "optimal": 0, "above": 0, "below": 0, "limit": 0, "with_split": 0}
        t0 = time.perf_counter()
        for j, (fam, G) in enumerate(graphs):
            row = {"problem": problem, "graph": j, "family": fam, "n": G.number_of_nodes(),
                   "m": G.number_of_edges(), "opt": "", "game": "", "game_splits": "", "status": ""}
            try:
                if problem == "splitonly":
                    k, proven = exact("splitonly", G, args.seconds)
                    k = k if proven else None
                else:
                    k = brute_force_twoclub(G, max_depth=8, max_seconds=args.seconds)
                best, ops = (None, None) if k is None else best_game_cost(
                    G, max_depth=k + 1, max_seconds=args.seconds, game=PROBLEMS[problem])
            except SearchLimit:
                k = best = None
            if k is None:
                row["status"] = "limit"
                stats["limit"] += 1
            else:
                row.update(opt=k, game=best if best is not None else f">{k + 1}",
                           game_splits=sum(o[0] == "split" for o in ops) if ops else 0)
                stats["checked"] += 1
                if best is None or best > k:
                    row["status"] = "ABOVE"
                    stats["above"] += 1
                    log(f"ABOVE {problem} graph {j}: opt {k} game {row['game']} edges {sorted(G.edges())}")
                elif best < k:
                    row["status"] = "BELOW"
                    stats["below"] += 1
                    log(f"BELOW (bug) {problem} graph {j}: opt {k} game {best}")
                else:
                    row["status"] = "ok"
                    stats["optimal"] += 1
                    stats["with_split"] += int(row["game_splits"]) > 0
            # validity of ordinary play on the same graph, budget rule on and off
            for bf in (1.0, 0.3):
                for pol in (RandomPolicy(seed=j), GreedyPolicy(), GreedyPolicy(seed=j)):
                    env = make_game(problem, G, bf)
                    run_episode(env, pol)
                    verify_episode(G, env)
            append_row(out, row)
        log(f"{problem}: {stats} ({time.perf_counter() - t0:.0f} s)")

        # bigger graphs: validity + budget rule, as used in M1
        bad = 0
        for j, (fam, G) in enumerate(tiny_graphs(60, 900, 10, 15)):
            for bf in (1.0, 2.0, 0.3):
                for pol in (RandomPolicy(seed=j), GreedyPolicy(seed=j)):
                    env = make_game(problem, G, bf)
                    run_episode(env, pol)
                    try:
                        verify_episode(G, env)
                    except AssertionError as e:
                        bad += 1
                        log(f"INVALID {problem} 10-15 graph {j}: {e}")
        log(f"{problem}: 360 episodes on 10-15 vertices, invalid {bad}")
        passed = stats["above"] == 0 and stats["below"] == 0 and bad == 0 and stats["checked"] > 0
        log(f"M0 {problem} {'PASSED' if passed else 'NOT PASSED'}")


if __name__ == "__main__":
    main()
