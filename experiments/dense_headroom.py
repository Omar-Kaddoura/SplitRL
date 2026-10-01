"""Phase-1 headroom test [D36]: on dense graphs, how far is local search from a
PROVEN lower bound? If it is already within about 1%, RL has little to win.

Per graph: GHCEVS; local search (one run with checkpoints, plus extra seeds);
best known = best of all; exact cover ILP attempt (capped); column-generation
lower bound (D35). Rows are appended as graphs finish (resumable), one graph
per worker at the lowest CPU priority.

Examples:
  python3 -m experiments.dense_headroom --workers 3                    # full run (server)
  python3 -m experiments.dense_headroom --sizes 40 --seeds 0 --pace-max-n 30 \\
          --ls-time 10 --ls-seeds 1 --lb-time 60 --out results/dense_smoke.csv  # smoke test
  python3 -m experiments.dense_headroom --summary-only
"""
import argparse
import json
import math
import statistics as st
import time
import traceback
from multiprocessing import Pool

import networkx as nx

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.cover_ilp import solve_cover
from src.exact.lower_bounds import cevs_lower_bound
from src.generators import from_config
from src.generators.pace import pace_instances
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search


def instances(a):
    if "synthetic" in a.sources:
        cfg = json.loads((ROOT / a.config).read_text())
        for n in a.sizes or cfg["sizes"]:
            for fam in cfg["families"]:
                for s in a.seeds:
                    yield ("synthetic", fam, n, s)
    if "pace" in a.sources:
        for inst in pace_instances(max_n=a.pace_max_n, min_density=a.pace_min_density):
            yield ("pace", inst.name, inst.params["n"], 0)


def load(spec, a):
    src, fam, n, seed = spec
    if src == "synthetic":
        cfg = json.loads((ROOT / a.config).read_text())
        return from_config(cfg, fam, n, seed).graph
    return next(i for i in pace_instances(max_n=n) if i.name == fam).graph


def job(args):
    spec, a = args
    be_gentle()
    src, fam, n, seed = spec
    row = dict(source=src, family=fam, n=n, seed=seed)
    t_all = time.perf_counter()
    try:
        G = load(spec, a)
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        gh = ghcevs(G)
        row.update(ghcevs=gh.k)
        marks = sorted(set(a.ls_marks) | {a.ls_time})
        ls = local_search(G, gh.clusters, time_budget=a.ls_time, seed=seed, checkpoints=marks)
        for t in marks:
            row[f"ls_{t:g}s"] = ls.checkpoints.get(t, ls.k)
        best, best_clusters = ls.k, ls.clusters
        for extra in range(1, a.ls_seeds):
            r = local_search(G, gh.clusters, time_budget=a.ls_time, seed=1000 * extra + seed)
            if r.k < best:
                best, best_clusters = r.k, r.clusters
        row["best_known"] = min(best, gh.k)
        opt = None
        if a.exact_time > 0:
            try:
                ex = solve_cover(G, time_limit=a.exact_time, max_nodes=a.exact_max_nodes)
                if ex.optimal:
                    opt = ex.k
                row["exact_status"] = "optimal" if ex.optimal else "time limit"
            except RuntimeError:
                row["exact_status"] = "too many candidate clusters"
        row["opt"] = opt if opt is not None else ""
        lb = cevs_lower_bound(G, init_clusters=best_clusters, ub=row["best_known"],
                              time_limit=a.lb_time, pricing_time=min(120, a.lb_time))
        row.update(lb=lb.lb, lb_converged=lb.converged, lp_value=round(lb.lp_value, 2),
                   lb_iters=lb.iterations, t_lb=round(lb.runtime, 1))
        if opt is not None and lb.lb > opt:
            raise AssertionError(f"lower bound {lb.lb} > optimum {opt}")
        row["error"] = ""
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:500]
    row["t_total"] = round(time.perf_counter() - t_all, 1)
    return row


def normalise(row, marks):
    cols = (["source", "family", "n", "seed", "m", "density", "ghcevs"] + [f"ls_{t:g}s" for t in marks] +
            ["best_known", "exact_status", "opt", "lb", "lb_converged", "lp_value", "lb_iters", "t_lb", "error", "t_total"])
    return {c: row.get(c, "") for c in cols}


def summary(out, marks):
    rows = [r for r in load_done(out, ["source", "family", "n", "seed"]).values() if not r["error"]]
    if not rows:
        print("no finished rows yet")
        return
    gap = lambda r, col: 100 * (float(r[col]) - float(r["lb"])) / max(float(r["lb"]), 1.0)
    print("Gap to the PROVEN lower bound, in % (mean over graphs). Small gap = little room for RL.")
    print(f"{'group':18s} {'n':>4s} {'graphs':>6s} {'LB=best':>7s} {'GHCEVS':>7s} "
          + " ".join(f"{'LS ' + format(t, 'g') + 's':>7s}" for t in marks) + f" {'best':>7s}")
    keys = sorted({(r["family"] if r["source"] == "synthetic" else "PACE", int(r["n"]) if r["source"] == "synthetic" else 0)
                   for r in rows})
    for fam, n in keys:
        R = [r for r in rows if (r["family"] if r["source"] == "synthetic" else "PACE") == fam
             and (r["source"] == "pace" or int(r["n"]) == n)]
        solved = sum(int(r["lb"]) == int(r["best_known"]) for r in R)
        cells = " ".join(f"{st.mean(gap(r, f'ls_{t:g}s') for r in R):7.2f}" for t in marks)
        print(f"{fam:18s} {('all' if n == 0 else n):>4} {len(R):6d} {solved:4d}/{len(R):<2d} "
              f"{st.mean(gap(r, 'ghcevs') for r in R):7.1f} {cells} {st.mean(gap(r, 'best_known') for r in R):7.2f}")
    last = f"ls_{max(marks):g}s"
    g = [gap(r, f"ls_{60:g}s") if f"ls_{60:g}s" in r else gap(r, last) for r in rows]
    big = sum(x > 1.0 for x in g)
    print(f"\nOver all {len(rows)} graphs: local search (60 s) is > 1% above the lower bound on {big} "
          f"({100 * big / len(rows):.0f}%); mean gap {st.mean(g):.2f}%, max {max(g):.2f}%.")
    print("'LB=best' = graphs where the bound proves the best-known answer optimal.")
    errs = [r for r in load_done(out, ["source", "family", "n", "seed"]).values() if r["error"]]
    if errs:
        print(f"{len(errs)} graphs failed; see the 'error' column in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dense.json")
    p.add_argument("--sources", nargs="*", default=["synthetic", "pace"])
    p.add_argument("--sizes", type=int, nargs="*")
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--pace-max-n", type=int, default=100)
    p.add_argument("--pace-min-density", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ls-time", type=float, default=120)
    p.add_argument("--ls-marks", type=float, nargs="*", default=[1, 10, 60])
    p.add_argument("--ls-seeds", type=int, default=3, help="local-search runs per graph (best = best known)")
    p.add_argument("--exact-time", type=float, default=300)
    p.add_argument("--exact-max-nodes", type=int, default=3_000_000)
    p.add_argument("--lb-time", type=float, default=900)
    p.add_argument("--out", default="results/dense_headroom.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    be_gentle()
    out = ROOT / a.out
    marks = sorted(set(a.ls_marks) | {a.ls_time})
    if not a.summary_only:
        done = load_done(out, ["source", "family", "n", "seed"])
        todo = [(s, a) for s in instances(a) if tuple(map(str, s)) not in done]
        print(f"{len(done)} graphs already in {a.out}; {len(todo)} to run with {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(job, todo):
                append_row(out, normalise(r, marks))
                msg = "ERROR" if r["error"] else (f"ls={r.get(f'ls_{a.ls_time:g}s')} best={r.get('best_known')} "
                                                  f"lb={r.get('lb')} ({'tight' if r.get('lb_converged') else 'not converged'})")
                print(f"{r['source']:9s} {r['family']:14s} n={r['n']:3} seed={r['seed']} {msg} [{r['t_total']}s]", flush=True)
    summary(out, marks)


if __name__ == "__main__":
    main()
