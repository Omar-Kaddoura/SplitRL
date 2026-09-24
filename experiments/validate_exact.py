"""Validate the exact solvers against brute-force search on tiny graphs:
all graphs with <= 6 nodes (networkx atlas) + random 7-node graphs.
Gentle: lowest CPU priority, 2 workers, capped memory/time per graph,
resumable (results/validate_exact.csv is appended row by row).
Run: python3 -m experiments.validate_exact [max_n] [n_random7] [workers]"""
import random
import sys
import time
from multiprocessing import Pool

import networkx as nx
from networkx.generators.atlas import graph_atlas_g

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.brute_force import StateLimit, brute_force_k
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import solve_ilp

OUT = ROOT / "results/validate_exact.csv"


def job(args):
    be_gentle()
    gid, edges, n = args
    G = nx.empty_graph(n)
    G.add_edges_from(edges)
    t = time.perf_counter()
    res = solve_cover(G, time_limit=60)
    slot = solve_ilp(G, time_limit=60).k
    try:                                             # BFS never needs to go deeper than res.k
        brute = brute_force_k(G, max_k=res.k)
        strict = brute_force_k(G, max_k=res.k, strict=True)
    except StateLimit:
        brute = strict = "skipped"
    return dict(graph=gid, n=n, m=len(edges), cover_ilp=res.k, cover_splits=res.n_split,
                slot_ilp=slot, brute=brute, brute_strict=strict,
                time=round(time.perf_counter() - t, 2))


def main(max_n=6, n_random7=40, workers=2):
    be_gentle()
    jobs = [(f"atlas{i}", list(G.edges()), G.number_of_nodes())
            for i, G in enumerate(graph_atlas_g()) if 1 <= G.number_of_nodes() <= max_n]
    rng = random.Random(0)
    for i in range(n_random7):
        G = nx.gnp_random_graph(7, rng.choice([0.3, 0.5, 0.7]), seed=i)
        jobs.append((f"gnp7_{i}", list(G.edges()), 7))
    done = load_done(OUT, ["graph"])
    todo = [j for j in jobs if (j[0],) not in done]
    print(f"{len(done)} graphs already done, {len(todo)} to go", flush=True)
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, todo), 1):
            append_row(OUT, r)
            if i % 25 == 0:
                print(f"{i}/{len(todo)} done", flush=True)

    rows = [r for r in load_done(OUT, ["graph"]).values() if r["graph"] in {j[0] for j in jobs}]
    ok = [r for r in rows if r["brute"] != "skipped"]
    bad = [r for r in ok if not (r["cover_ilp"] == r["slot_ilp"] == r["brute"] == r["brute_strict"])]
    bad += [r for r in rows if r["cover_ilp"] != r["slot_ilp"] and r not in bad]
    print(f"{len(rows)} graphs; brute force finished on {len(ok)} "
          f"(skipped {len(rows) - len(ok)} over budget); max k checked = "
          f"{max(int(r['cover_ilp']) for r in ok)}; optimum uses a split in "
          f"{sum(int(r['cover_splits']) > 0 for r in ok)} of them; mismatches: {len(bad)}")
    for r in bad[:10]:
        print("MISMATCH", r)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
