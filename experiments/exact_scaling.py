"""Exact CEVS vs GHCEVS on the generator presets. Appends to
results/exact_scaling.csv (resumable). Gentle: one graph at a time at the
lowest CPU priority; each ILP stops after TIME_LIMIT seconds and is then
reported as not optimal.
Run: python3 -m experiments.exact_scaling [sizes...]   (default 20 40 60)"""
import json
import math
import statistics as st
import sys

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.cover_ilp import solve_cover
from src.generators import from_config
from src.heuristics.ghcevs import ghcevs

OUT = ROOT / "results/exact_scaling.csv"
SEEDS = range(10)
TIME_LIMIT = 300


def run(sizes):
    cfg = json.loads((ROOT / "configs/generators.json").read_text())
    done = load_done(OUT, ["family", "n", "seed"])
    for n in sizes:
        for fam in cfg["families"]:
            for seed in SEEDS:
                if (fam, str(n), str(seed)) in done:
                    continue
                inst = from_config(cfg, fam, n, seed)
                ex = solve_cover(inst.graph, time_limit=TIME_LIMIT)
                gh = ghcevs(inst.graph)
                append_row(OUT, dict(
                    family=fam, n=n, seed=seed, m=inst.graph.number_of_edges(),
                    exact_k=ex.k if ex.k is not None else "", optimal=ex.optimal,
                    lower_bound=ex.lower_bound, exact_splits=ex.n_split if ex.n_split is not None else "",
                    exact_time=round(ex.runtime, 3), candidates=ex.slots, ghcevs_k=gh.k,
                    ghcevs_splits=gh.n_split, ghcevs_time=round(gh.runtime, 4),
                    k_upper=inst.k_upper if inst.k_upper is not None else "", status=ex.status))
                print(f"{fam:8s} n={n:3d} seed={seed} exact={ex.k} "
                      f"({'opt' if ex.optimal else 'NOT opt'}, {ex.runtime:.1f}s) ghcevs={gh.k}", flush=True)
    return cfg


def summary(cfg, sizes):
    rows = list(load_done(OUT, ["family", "n", "seed"]).values())
    print("gap % = mean (GHCEVS k - optimal k) / optimal k, over graphs solved to optimality")
    print(f"{'family':8s} {'n':>3s} {'solved':>6s} {'opt k':>7s} {'GHCEVS k':>8s} {'gap %':>6s} {'max t (s)':>9s}")
    for n in sizes:
        for fam in cfg["families"]:
            R = [r for r in rows if r["family"] == fam and int(r["n"]) == n]
            S = [r for r in R if r["optimal"] == "True"]
            f = lambda xs: st.mean(xs) if xs else math.nan
            opt = f([int(r["exact_k"]) for r in S])
            gk = f([int(r["ghcevs_k"]) for r in S])
            gap = f([100 * (int(r["ghcevs_k"]) - int(r["exact_k"])) / max(int(r["exact_k"]), 1) for r in S])
            tmax = max((float(r["exact_time"]) for r in R), default=math.nan)
            print(f"{fam:8s} {n:3d} {len(S):>3d}/{len(R):<2d} {opt:7.1f} {gk:8.1f} {gap:6.1f} {tmax:9.1f}")


if __name__ == "__main__":
    be_gentle()
    sizes = [int(x) for x in sys.argv[1:]] or [20, 40, 60]
    summary(run(sizes), sizes)
