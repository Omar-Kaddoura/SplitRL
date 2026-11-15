"""Checkpoint M0, part 2: how the game behaves without learning.

On each graph of configs/m0_rollouts.json it plays: the random player
(several seeds), the greedy conflict player (one fixed run + seeded
tie-breaks) and GHCEVS (outside the game, the published baseline), and it
solves the graph exactly when it is small enough. Every game episode is
re-checked by the independent replay checker.

It answers, before any training:
  - is every episode a valid solution, and how often does the budget rule fire?
  - how long is an episode and how many ms does one step take?
  - how far are random / greedy / GHCEVS from each other and from the optimum
    (= how much room there is for a learned player)?

Resumable. Output: results/m0_rollouts.csv
Run: python3 -u -m experiments.m0_rollouts [--limit N] [--out FILE]
"""
import argparse
import json
import statistics as st
import time

from experiments import ROOT, append_row, load_done, log
from direct_conflict_rl.env import ConflictEnv
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.replay import family_cost, verify_episode
from direct_conflict_rl.reused.exact.cover_ilp import solve_cover
from direct_conflict_rl.reused.generators import make
from direct_conflict_rl.reused.heuristics.ghcevs import ghcevs

OUT = ROOT / "results" / "m0_rollouts.csv"


def play(G, policy, budget_factor):
    env = ConflictEnv(G, budget_factor=budget_factor)
    t0 = time.perf_counter()
    run_episode(env, policy)
    sec = time.perf_counter() - t0
    family = verify_episode(G, env)
    s = env.summary()
    s["family_cost"] = family_cost(G, family)      # cheapest cost of the clusters it ended with
    s["ms_per_step"] = round(1000 * sec / max(1, s["steps"]), 3)
    return s


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "m0_rollouts.json"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N graphs (smoke test)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = args.out
    cfg = json.loads(open(args.config).read())
    done = load_done(OUT, ["graph"])
    todo = [(g["family"], n, seed, g["params"])
            for g in cfg["groups"] for n in g["sizes"] for seed in range(cfg["graphs_per_cell"])][:args.limit]
    for j, (family, n, seed, params) in enumerate(todo):
        name = f"{family}_{params.get('tag', '')}_n{n}_s{seed}"
        if (name,) in done:
            continue
        inst = make(family, seed, n=n, **{k: v for k, v in params.items() if k != "tag"})
        G = inst.graph
        row = {"graph": name, "family": family, "n": n, "m": G.number_of_edges()}

        rand = [play(G, RandomPolicy(seed=s), cfg["budget_factor"]) for s in range(cfg["random_runs"])]
        row.update(random_k_mean=round(st.mean(r["k"] for r in rand), 1),
                   random_k_min=min(r["k"] for r in rand),
                   random_truncated=sum(r["truncated"] for r in rand),
                   random_steps_mean=round(st.mean(r["steps"] for r in rand), 1))
        # random play with the budget rule off: does it end by itself, and how late?
        free = [play(G, RandomPolicy(seed=s), cfg["free_budget_factor"]) for s in range(cfg["free_runs"])]
        row.update(free_steps_max=max(r["steps"] for r in free),
                   free_truncated=sum(r["truncated"] for r in free))

        g1 = play(G, GreedyPolicy(), cfg["budget_factor"])
        gn = [play(G, GreedyPolicy(seed=s), cfg["budget_factor"]) for s in range(cfg["greedy_runs"])]
        row.update(greedy_k=g1["k"], greedy_splits=g1["n_split"], greedy_truncated=int(g1["truncated"]),
                   greedy_family_cost=g1["family_cost"], greedy_best_k=min(r["k"] for r in gn + [g1]),
                   ms_per_step=g1["ms_per_step"])

        t0 = time.perf_counter()
        res = ghcevs(G)
        row.update(ghcevs_k=res.k, ghcevs_splits=res.n_split, ghcevs_seconds=round(time.perf_counter() - t0, 3))

        k_opt = ""
        if n <= cfg["exact_max_n"]:
            try:
                ex = solve_cover(G, time_limit=cfg["exact_seconds"], max_candidates=2_000_000)
                k_opt = ex.k if ex.optimal else ""
            except RuntimeError:
                pass
        row.update(k_opt=k_opt, k_upper=inst.k_upper if inst.k_upper is not None else "")
        append_row(OUT, row)
        log(f"{j + 1}/{len(todo)} {name}: m={row['m']} opt={k_opt} ghcevs={res.k} greedy={g1['k']} "
            f"(best {row['greedy_best_k']}) random={row['random_k_mean']} "
            f"trunc={row['random_truncated']}/{cfg['random_runs']} free_max_steps={row['free_steps_max']} "
            f"{row['ms_per_step']} ms/step")

    rows = list(load_done(OUT, ["graph"]).values())
    log("SUMMARY by family (mean cost; lower is better)")
    for fam in sorted({r["graph"].rsplit("_n", 1)[0] for r in rows}):
        rs = [r for r in rows if r["graph"].rsplit("_n", 1)[0] == fam]
        mean = lambda key: round(st.mean(float(r[key]) for r in rs), 1)
        log(f"  {fam}: graphs={len(rs)} m={mean('m')} ghcevs={mean('ghcevs_k')} greedy={mean('greedy_k')} "
            f"greedy_best={mean('greedy_best_k')} random={mean('random_k_mean')} "
            f"greedy_truncated={sum(int(r['greedy_truncated']) for r in rs)} "
            f"random_truncated={sum(int(r['random_truncated']) for r in rs)} "
            f"free_truncated={sum(int(r['free_truncated']) for r in rs)} ms/step={mean('ms_per_step')}")


if __name__ == "__main__":
    main()
