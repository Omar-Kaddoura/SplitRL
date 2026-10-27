"""Phase 4, item 1 [D63]: distance to the optimum on the M3 graphs.

The M3 test graphs (ER 30%/50% with 60-100 nodes, dense LFR, planted groups,
PACE 41-100; configs/rl_m3.json) are beyond the exact solver, so M3 reported
"% above the best known answer". Here every graph gets a PROVEN lower bound
(column generation, src/exact/lower_bounds.py, D35/D63). The bound does not
depend on any method, so later evaluations on the same graphs (e.g. the final
Phase 4 run) reuse this CSV.

Per graph: GHCEVS -> local search (--ls-time s) for good starting columns; the
upper bound for the Lagrangian is the best of that and the best known value in
the evaluation CSV; then the bound for --lb-time s. One graph per worker,
fresh process per graph, lowest CPU priority, rows appended (resumable).

Summary: per group, % above the PROVEN bound for each method of the
evaluation CSV, and on how many graphs the bound proves the best known value
optimal.
  python3 -u -m experiments.dense_bound --workers 4                      # full run
  python3 -u -m experiments.dense_bound --limit 4 --lb-time 60 --ls-time 5 --out results/dense_bound_smoke.csv
  python3 -m experiments.dense_bound --summary-only [--eval results/m3_eval.csv]
"""
import argparse
import json
import multiprocessing
import statistics as st
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

from experiments.common import ROOT, append_row, be_gentle, load_done
from experiments.eval_m3 import group_of, test_graphs
from src.exact.lower_bounds import cevs_lower_bound
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search

KEYS = ["family", "n", "seed"]
COLS = KEYS + ["m", "ghcevs", "ls", "ub", "lb", "lb_converged", "lp_value", "lb_iters", "t_lb", "error", "t_total"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def job(args):
    (fam, n, seed), a, known = args
    be_gentle()
    cfg = json.loads((ROOT / a.config).read_text())
    G = next(build() for _, f, nn, s, build in test_graphs(cfg) if (f, nn, s) == (fam, n, seed))
    row = dict(family=fam, n=n, seed=seed, m=G.number_of_edges(), error="")
    tag = f"{fam} n={n} seed={seed}"
    t0 = time.perf_counter()
    try:
        gh = ghcevs(G)
        ls = local_search(G, gh.clusters, time_budget=a.ls_time, seed=seed)
        ub = min(ls.k, gh.k, known) if known is not None else min(ls.k, gh.k)
        row.update(ghcevs=gh.k, ls=ls.k, ub=ub)
        last = [0.0]

        def progress(it, lb_now, lp_now, sec):
            if sec - last[0] >= 60:
                last[0] = sec
                log(f"  {tag}: {int(sec)}s proven >= {lb_now}, LP {lp_now:.1f}, best known {ub} (iteration {it})")

        r = cevs_lower_bound(G, init_clusters=ls.clusters, ub=ub, time_limit=a.lb_time, progress=progress)
        if r.lb > ub:
            raise AssertionError(f"lower bound {r.lb} > known solution {ub}")
        row.update(lb=r.lb, lb_converged=r.converged, lp_value=round(r.lp_value, 2),
                   lb_iters=r.iterations, t_lb=round(r.runtime, 1))
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:500]
    row["t_total"] = round(time.perf_counter() - t0, 1)
    return {c: row.get(c, "") for c in COLS}


def summary(out, eval_csv):
    rows = [r for r in load_done(out, KEYS).values() if not r["error"]]
    if not rows:
        print("no finished rows yet")
        return
    ev = load_done(eval_csv, KEYS) if eval_csv.exists() else {}
    methods = [c for c in next(iter(ev.values()), {}) if c.endswith(("_h1", "_t0.1n", "_t0.3n")) or c in ("ghcevs", "best_known")]
    methods = [c for c in methods if not c.endswith("_games")]
    gap = lambda k, lb: 100 * (float(k) - lb) / max(lb, 1.0)
    print(f"% above the PROVEN lower bound (mean; an upper limit on the distance to the optimum). Eval: {eval_csv.name}")
    groups = {}
    for r in rows:
        groups.setdefault(group_of(r), []).append(r)
    print(f"{'group':16s} {'graphs':>6s} {'opt proven':>10s} {'ub vs lb':>8s} " + " ".join(f"{m:>13s}" for m in methods))
    for g in sorted(groups) + ["ALL"]:
        R = rows if g == "ALL" else groups[g]
        proven = sum(int(r["lb"]) == int(r["ub"]) for r in R)
        cells = []
        for m in methods:
            v = [gap(ev[k][m], float(r["lb"])) for r in R if (k := tuple(r[x] for x in KEYS)) in ev and ev[k].get(m)]
            cells.append(f"{st.mean(v):13.2f}" if v else f"{'-':>13s}")
        print(f"{g:16s} {len(R):6d} {proven:5d}/{len(R):<4d} {st.mean(gap(r['ub'], float(r['lb'])) for r in R):8.2f} "
              + " ".join(cells))
    print("'opt proven' = graphs where the bound equals the best known answer (that answer is optimal).")
    print("'ub vs lb' = best known answer vs bound: the remaining uncertainty about the optimum.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/rl_m3.json")
    p.add_argument("--eval", default="results/m3_eval.csv", help="evaluation CSV: best known values and methods")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ls-time", type=float, default=30)
    p.add_argument("--lb-time", type=float, default=900)
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    p.add_argument("--out", default="results/dense_bound.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    be_gentle()
    out, eval_csv = ROOT / a.out, ROOT / a.eval
    if not a.summary_only:
        ev = load_done(eval_csv, KEYS) if eval_csv.exists() else {}
        done = {k: r for k, r in load_done(out, KEYS).items() if not r["error"]}   # failed graphs run again
        specs = [(f, n, s) for _, f, n, s, _ in test_graphs(json.loads((ROOT / a.config).read_text()))]
        specs = specs[:a.limit] if a.limit else specs
        todo = []
        for spec in specs:
            k = tuple(map(str, spec))
            if k not in done:
                bk = ev.get(k, {}).get("best_known")
                todo.append((spec, a, int(bk) if bk else None))
        log(f"{len(done)} graphs already in {a.out}; {len(todo)} to run, {a.workers} workers, "
            f"about {len(todo) * (a.lb_time + a.ls_time + 30) / a.workers / 3600:.1f} h")
        t0, finished = time.perf_counter(), 0
        with Pool(a.workers, maxtasksperchild=1) as pool:
            it = pool.imap_unordered(job, todo)
            while finished < len(todo):
                try:
                    r = it.next(timeout=300)
                except multiprocessing.TimeoutError:
                    log(f"... {finished}/{len(todo)} graphs done, {int(time.perf_counter() - t0) // 60} min elapsed")
                    continue
                finished += 1
                append_row(out, r)
                if r["error"]:
                    msg = "ERROR (see CSV)"
                else:
                    gap = 100 * (r["ub"] - r["lb"]) / max(r["lb"], 1)
                    msg = (f"best known {r['ub']}, proven bound {r['lb']} "
                           + ("(optimal)" if r["lb"] == r["ub"] else f"(gap {gap:.2f}%)"))
                log(f"{finished}/{len(todo)} {r['family']} n={r['n']} seed={r['seed']}: {msg}")
    summary(out, eval_csv)


if __name__ == "__main__":
    main()
