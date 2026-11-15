"""Checkpoint M0, part 1 (decision N10): can the game reach the true optimum?

For every graph with at most 6 vertices (networkx atlas) and 40 random
7-vertex graphs: exact CEVS optimum (cover ILP) vs the best possible play of
the game (breadth-first search over its states, up to optimum + 2).

  gap = 0   the game's rules lose nothing on this graph
  gap > 0   the rules (fixed split rule, locks, copies apart) cost that many
            extra operations even with perfect play
  gap < 0   a bug: the game would beat the proven optimum

Resumable. Output: results/m0_completeness.csv
Run: python3 -u -m experiments.m0_completeness [--limit N] [--seconds 120] [--out FILE]
"""
import argparse
import random
import time

import networkx as nx

from experiments import ROOT, append_row, load_done, log
from direct_conflict_rl.mdp_search import SearchLimit, best_game_cost
from direct_conflict_rl.replay import clean_family, family_cost, final_clusters, replay
from direct_conflict_rl.reused.exact.cover_ilp import solve_cover

OUT = ROOT / "results" / "m0_completeness.csv"


def graphs():
    for i, G in enumerate(nx.graph_atlas_g()):
        if 3 <= G.number_of_nodes() <= 6 and G.number_of_edges() >= 2:
            yield f"atlas{i}", nx.convert_node_labels_to_integers(G)
    rng = random.Random(7)
    for s in range(40):
        yield f"rand7_{s}", nx.gnp_random_graph(7, rng.uniform(0.3, 0.7), seed=s)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N graphs (smoke test)")
    ap.add_argument("--seconds", type=float, default=120, help="search time per graph")
    ap.add_argument("--states", type=int, default=300_000)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = args.out
    done = load_done(OUT, ["graph"])
    todo = list(graphs())[:args.limit]
    for j, (name, G) in enumerate(todo):
        if (name,) in done:
            continue
        t0 = time.perf_counter()
        k_opt = solve_cover(G, time_limit=60).k
        row = {"graph": name, "n": G.number_of_nodes(), "m": G.number_of_edges(), "k_opt": k_opt,
               "k_game": "", "gap": "", "status": "", "splits_in_game_solution": "", "seconds": ""}
        try:
            k_game, ops = best_game_cost(G, max_depth=k_opt + 2, max_states=args.states,
                                         max_seconds=args.seconds)
            if k_game is None:
                row.update(status="gap>2")
            else:
                adj, origin = replay(G, ops, check=True)
                assert family_cost(G, clean_family(final_clusters(adj, origin))) <= k_game
                row.update(k_game=k_game, gap=k_game - k_opt, status="ok",
                           splits_in_game_solution=sum(o[0] == "split" for o in ops))
        except SearchLimit as e:
            row.update(status=f"skipped: {e}")
        row["seconds"] = round(time.perf_counter() - t0, 2)
        append_row(OUT, row)
        if row["status"] != "ok" or row["gap"] != 0:
            log(f"{j + 1}/{len(todo)} {name}: k_opt={k_opt} k_game={row['k_game']} {row['status']}")
        elif (j + 1) % 25 == 0:
            log(f"{j + 1}/{len(todo)} done")

    names = {name for name, _ in todo}
    rows = [r for r in load_done(OUT, ["graph"]).values() if r["graph"] in names]
    ok = [r for r in rows if r["status"] == "ok"]
    gaps = [int(r["gap"]) for r in ok]
    log(f"SUMMARY graphs={len(rows)} searched={len(ok)} "
        f"gap0={sum(g == 0 for g in gaps)} gap1={sum(g == 1 for g in gaps)} gap2={sum(g == 2 for g in gaps)} "
        f"gap>2={sum(r['status'] == 'gap>2' for r in rows)} "
        f"skipped={sum(r['status'].startswith('skipped') for r in rows)} "
        f"BUG(gap<0)={sum(g < 0 for g in gaps)} "
        f"optimal_solutions_with_a_split={sum(int(r['splits_in_game_solution']) > 0 for r in ok if int(r['gap']) == 0)}")
    if any(g < 0 for g in gaps):
        raise SystemExit("FAILED: the game beat the proven optimum on some graph")


if __name__ == "__main__":
    main()
