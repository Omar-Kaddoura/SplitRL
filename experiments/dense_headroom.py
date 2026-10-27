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
import multiprocessing
import resource
import statistics as st
import sys
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

import networkx as nx

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.cover_ilp import solve_cover
from src.exact.lower_bounds import cevs_lower_bound
from src.generators import from_config
from src.generators.pace import pace_instances
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search


def log(msg):
    """Timestamped progress line; flushed so `tail -f` on the log shows it at once."""
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def instances(a):
    if "synthetic" in a.sources:
        cfg = json.loads((ROOT / a.config).read_text())
        for n in a.sizes or cfg["sizes"]:
            for fam in a.families or cfg["families"]:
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
    tag = f"{fam} n={n} seed={seed}" if src == "synthetic" else f"PACE {fam} (n={n})"
    t_all = time.perf_counter()
    try:
        G = load(spec, a)
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        log(f"  start   {tag}: {G.number_of_edges()} edges, density {row['density']}")
        gh = ghcevs(G)
        row.update(ghcevs=gh.k)
        log(f"  {tag}: GHCEVS k={gh.k}; local search 1/{a.ls_seeds} ({a.ls_time:g}s)")
        marks = sorted(set(a.ls_marks) | {a.ls_time})
        ls = local_search(G, gh.clusters, time_budget=a.ls_time, seed=seed, checkpoints=marks)
        for t in marks:
            row[f"ls_{t:g}s"] = ls.checkpoints.get(t, ls.k)
        best, best_clusters = ls.k, ls.clusters
        log(f"  {tag}: local search 1/{a.ls_seeds} k={ls.k}")
        for extra in range(1, a.ls_seeds):
            r = local_search(G, gh.clusters, time_budget=a.ls_time, seed=1000 * extra + seed)
            if r.k < best:
                best, best_clusters = r.k, r.clusters
            log(f"  {tag}: local search {extra + 1}/{a.ls_seeds} k={r.k} (best {best})")
        row["best_known"] = min(best, gh.k)
        opt = None
        if a.exact_time > 0:
            log(f"  {tag}: exact solver attempt (up to {a.exact_time:g}s)")
            try:
                ex = solve_cover(G, time_limit=a.exact_time, max_nodes=a.exact_max_nodes,
                                 max_candidates=a.exact_max_candidates)
                if ex.optimal:
                    opt = ex.k
                row["exact_status"] = "optimal" if ex.optimal else "time limit"
            except RuntimeError:
                row["exact_status"] = "too many candidate clusters"
            except Exception as e:                     # never lose the graph's other results
                row["exact_status"] = f"error: {type(e).__name__}: {e}"[:200]
            log(f"  {tag}: exact solver -> {row['exact_status']}" + (f", optimum {opt}" if opt is not None else ""))
        row["opt"] = opt if opt is not None else ""
        log(f"  {tag}: lower bound (up to {fmt(a.lb_time)}), best known = {row['best_known']}")
        last = [0.0]

        def lb_progress(it, lb_now, lp_now, sec):
            if sec - last[0] >= 30:
                last[0] = sec
                log(f"  {tag}: lower bound {fmt(sec)}: proven >= {lb_now}, LP {lp_now:.1f}, "
                    f"best known {row['best_known']} (iteration {it})")

        lb = cevs_lower_bound(G, init_clusters=best_clusters, ub=row["best_known"],
                              time_limit=a.lb_time, progress=lb_progress)
        row.update(lb=lb.lb, lb_converged=lb.converged, lp_value=round(lb.lp_value, 2),
                   lb_iters=lb.iterations, t_lb=round(lb.runtime, 1))
        if opt is not None and lb.lb > opt:
            raise AssertionError(f"lower bound {lb.lb} > optimum {opt}")
        row["error"] = ""
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:500]
    row["t_total"] = round(time.perf_counter() - t_all, 1)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # KB on Linux, bytes on macOS
    row["peak_mem_mb"] = round(rss / 1024 if sys.platform != "darwin" else rss / 2**20)
    return row


def normalise(row, marks):
    cols = (["source", "family", "n", "seed", "m", "density", "ghcevs"] + [f"ls_{t:g}s" for t in marks] +
            ["best_known", "exact_status", "opt", "lb", "lb_converged", "lp_value", "lb_iters", "t_lb", "error",
             "t_total", "peak_mem_mb"])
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
    p.add_argument("--families", nargs="*", help="only these synthetic presets (default: all)")
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--pace-max-n", type=int, default=100)
    p.add_argument("--pace-min-density", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=2,
                   help="graphs in parallel; each dense n=100 graph can need several GB (see RUN_ON_SERVER.md)")
    p.add_argument("--ls-time", type=float, default=120)
    p.add_argument("--ls-marks", type=float, nargs="*", default=[1, 10, 60])
    p.add_argument("--ls-seeds", type=int, default=3, help="local-search runs per graph (best = best known)")
    p.add_argument("--exact-time", type=float, default=300)
    p.add_argument("--exact-max-nodes", type=int, default=3_000_000)
    p.add_argument("--exact-max-candidates", type=int, default=200_000,
                   help="give up the exact attempt beyond this many candidate clusters (memory guard)")
    p.add_argument("--lb-time", type=float, default=900)
    p.add_argument("--out", default="results/dense_headroom.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    be_gentle()
    out = ROOT / a.out
    marks = sorted(set(a.ls_marks) | {a.ls_time})
    if not a.summary_only:
        done = {k: r for k, r in load_done(out, ["source", "family", "n", "seed"]).items()
                if not r["error"]}                         # failed graphs are run again
        todo = [(s, a) for s in instances(a) if tuple(map(str, s)) not in done]
        total = len(todo)
        log(f"{len(done)} graphs already in {a.out}; {total} to run with {a.workers} workers")
        t0, finished, times = time.perf_counter(), 0, []
        with Pool(a.workers, maxtasksperchild=1) as pool:     # fresh process per graph frees memory
            it = pool.imap_unordered(job, todo)
            while finished < total:
                try:
                    r = it.next(timeout=60)
                except multiprocessing.TimeoutError:          # heartbeat once a minute
                    el = time.perf_counter() - t0
                    eta = (f", about {fmt(st.mean(times) * (total - finished) / a.workers)} left"
                           if times else "")
                    log(f"... running: {finished}/{total} graphs done, {fmt(el)} elapsed{eta}")
                    continue
                finished += 1
                times.append(r["t_total"])
                append_row(out, normalise(r, marks))
                msg = "ERROR (see CSV)" if r["error"] else (
                    f"local search {r.get(f'ls_{a.ls_time:g}s')}, best {r.get('best_known')}, "
                    f"lower bound {r.get('lb')} ({'proven optimal' if str(r.get('lb')) == str(r.get('best_known')) else 'gap remains'})")
                eta = fmt(st.mean(times) * (total - finished) / a.workers)
                log(f"DONE {finished}/{total}: {r['family']} n={r['n']} seed={r['seed']}: {msg} "
                    f"[{fmt(r['t_total'])}, peak {r.get('peak_mem_mb')} MB; about {eta} left]")
    summary(out, marks)


if __name__ == "__main__":
    main()
