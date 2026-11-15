"""Non-learned baselines vs the optimum on the generator presets [D23-D25].
Needs results/exact_scaling.csv (optimal k). Appends to results/baselines.csv
(resumable), one graph at a time at the lowest CPU priority.
Run: python3 -m experiments.baselines [sizes...]   (default 20 40 60)"""
import json
import math
import statistics as st
import sys

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search

OUT = ROOT / "results/baselines.csv"
SEEDS = range(10)
METHODS = ["ghcevs", "ghcevs_re", "bo10", "bo50", "ls1", "ls5", "ilp5"]


def run(sizes):
    cfg = json.loads((ROOT / "configs/generators.json").read_text())
    opt = {k: r for k, r in load_done(ROOT / "results/exact_scaling.csv", ["family", "n", "seed"]).items()
           if r["optimal"] == "True"}
    done = load_done(OUT, ["family", "n", "seed"])
    for n in sizes:
        for fam in cfg["families"]:
            for seed in SEEDS:
                key = (fam, str(n), str(seed))
                if key in done or key not in opt:
                    continue
                G = from_config(cfg, fam, n, seed).graph
                gh = ghcevs(G)
                b10, _ = best_of_n(G, n=10, seed=seed)
                b50, _ = best_of_n(G, n=50, seed=seed)
                l1 = local_search(G, gh.clusters, time_budget=1, seed=seed)
                l5 = local_search(G, gh.clusters, time_budget=5, seed=seed)
                ilp = solve_cover(G, time_limit=5)
                row = dict(family=fam, n=n, seed=seed, opt=int(opt[key]["exact_k"]),
                           ghcevs=gh.k, ghcevs_re=cevs_cost(G, gh.clusters),
                           bo10=b10.k, bo50=b50.k, ls1=l1.k, ls5=l5.k,
                           ilp5=ilp.k if ilp.k is not None else "",
                           t_ghcevs=round(gh.runtime, 4), t_bo10=round(b10.runtime, 3),
                           t_bo50=round(b50.runtime, 3), t_ls1=round(l1.runtime, 3),
                           t_ls5=round(l5.runtime, 3), t_ilp5=round(ilp.runtime, 3),
                           ls5_iters=l5.iterations)
                append_row(OUT, row)
                print(" ".join(f"{k}={row[k]}" for k in ["family", "n", "seed", "opt"] + METHODS), flush=True)
    return cfg


def summary(cfg, sizes):
    rows = list(load_done(OUT, ["family", "n", "seed"]).values())
    print("mean gap to optimum in % (and #graphs solved optimally), per method")
    print(f"{'family':8s} {'n':>3s} " + " ".join(f"{m:>11s}" for m in METHODS))
    for n in sizes:
        for fam in cfg["families"]:
            R = [r for r in rows if r["family"] == fam and int(r["n"]) == n]
            if not R:
                continue
            cells = []
            for m in METHODS:
                S = [r for r in R if r[m] != ""]
                gaps = [100 * (int(r[m]) - int(r["opt"])) / max(int(r["opt"]), 1) for r in S]
                hits = sum(int(r[m]) == int(r["opt"]) for r in S)
                cells.append(f"{st.mean(gaps) if gaps else math.nan:5.1f} ({hits:2d})")
            print(f"{fam:8s} {n:3d} " + " ".join(f"{c:>11s}" for c in cells))


if __name__ == "__main__":
    be_gentle()
    sizes = [int(x) for x in sys.argv[1:]] or [20, 40, 60]
    summary(run(sizes), sizes)
