"""Sanity summary of the generators: graph stats + GHCEVS k vs the planted
upper bound. Writes results/generator_summary.csv.
Run: python3 -m experiments.generator_summary"""
import csv
import json
import statistics as st
from pathlib import Path

import networkx as nx

from src.generators import from_config
from src.heuristics.ghcevs import ghcevs

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(10)


def main():
    cfg = json.loads((ROOT / "configs/generators.json").read_text())
    rows = []
    for fam in cfg["families"]:
        for n in cfg["sizes"]:
            for seed in SEEDS:
                inst = from_config(cfg, fam, n, seed)
                G = inst.graph
                gs, gn = ghcevs(G), ghcevs(G, allow_split=False)
                rows.append(dict(
                    family=fam, n=n, seed=seed, m=G.number_of_edges(),
                    density=round(nx.density(G), 4),
                    clustering=round(nx.average_clustering(G), 4),
                    n_comms=len(inst.communities) if inst.communities else "",
                    memb_per_v=round(sum(map(len, inst.communities)) / n, 3) if inst.communities else "",
                    k_upper=inst.k_upper if inst.k_upper is not None else "",
                    ghcevs_k=gs.k, ghcevs_splits=gs.n_split, ghcevs_time=round(gs.runtime, 4),
                    ghcevs_nosplit_k=gn.k))
    out = ROOT / "results/generator_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'family':8s} {'n':>3s} {'m':>6s} {'dens':>5s} {'clust':>5s} {'k_upper':>7s} "
          f"{'GHCEVS k':>8s} {'splits':>6s} {'no-split k':>10s}")
    for fam in cfg["families"]:
        for n in cfg["sizes"]:
            R = [r for r in rows if r["family"] == fam and r["n"] == n]
            mean = lambda key: st.mean(r[key] for r in R)
            ku = f"{mean('k_upper'):7.1f}" if R[0]["k_upper"] != "" else f"{'-':>7s}"
            print(f"{fam:8s} {n:3d} {mean('m'):6.1f} {mean('density'):5.2f} {mean('clustering'):5.2f} "
                  f"{ku} {mean('ghcevs_k'):8.1f} {mean('ghcevs_splits'):6.1f} {mean('ghcevs_nosplit_k'):10.1f}")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
