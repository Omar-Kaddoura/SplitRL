"""Large-graph scaling test [D26]: does local search stay near-optimal, and
where does the exact ILP stop finishing? Meant for a server, not the laptop.

Per graph: GHCEVS, best-of-N (time-capped), local search (one run, best k
recorded at several checkpoints), and the time-limited cover ILP (best k +
lower bound). Rows are appended to the output CSV as each graph finishes,
so the run can be stopped and resumed with the same command.

Examples:
  python3 -m experiments.large_scaling --workers 8
  python3 -m experiments.large_scaling --sizes 200 500 --seeds 0 1 --ilp-time 600
  python3 -m experiments.large_scaling --summary-only
"""
import argparse
import json
import math
import statistics as st
import time
import traceback
from multiprocessing import Pool

from experiments.common import ROOT, append_row, be_gentle, load_done
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search


def job(args):
    fam, n, seed, cfg, a = args
    be_gentle()
    row = dict(family=fam, n=n, seed=seed)
    t_all = time.perf_counter()
    try:
        inst = from_config(cfg, fam, n, seed)
        G = inst.graph
        row.update(m=G.number_of_edges(), k_upper=inst.k_upper if inst.k_upper is not None else "")
        gh = ghcevs(G)
        row.update(ghcevs=gh.k, ghcevs_re=cevs_cost(G, gh.clusters), t_ghcevs=round(gh.runtime, 3))
        bo, runs = best_of_n(G, n=a.bo_n, seed=seed, time_budget=a.bo_time)
        row.update(bo=bo.k, bo_runs=runs, t_bo=round(bo.runtime, 2))
        marks = sorted(set(a.ls_marks) | {a.ls_time})
        ls = local_search(G, gh.clusters, time_budget=a.ls_time, seed=seed, checkpoints=marks)
        for t in marks:
            row[f"ls_{t:g}s"] = ls.checkpoints.get(t, ls.k)
        row.update(ls_iters=ls.iterations, ls_splits=ls.n_split)
        if a.ilp_time > 0:
            try:
                ex = solve_cover(G, time_limit=a.ilp_time)
                row.update(ilp=ex.k if ex.k is not None else "", ilp_optimal=ex.optimal,
                           ilp_lb=round(ex.lower_bound, 2) if math.isfinite(ex.lower_bound) else "",
                           ilp_candidates=ex.slots, t_ilp=round(ex.runtime, 1), ilp_status=ex.status)
            except (RuntimeError, MemoryError) as e:          # e.g. too many candidate clusters
                row.update(ilp="", ilp_optimal=False, ilp_lb="", ilp_candidates="", t_ilp="",
                           ilp_status=f"failed: {e}"[:200])
        row["error"] = ""
    except Exception:                                          # record, don't kill the run
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:500]
    row["t_total"] = round(time.perf_counter() - t_all, 1)
    return row



def normalise(row, marks):
    """Same columns in every row, so the CSV stays rectangular."""
    cols = (["family", "n", "seed", "m", "k_upper", "ghcevs", "ghcevs_re", "t_ghcevs", "bo",
             "bo_runs", "t_bo"] + [f"ls_{t:g}s" for t in marks] +
            ["ls_iters", "ls_splits", "ilp", "ilp_optimal", "ilp_lb", "ilp_candidates", "t_ilp",
             "ilp_status", "error", "t_total"])
    return {c: row.get(c, "") for c in cols}


def summary(out, marks):
    rows = [r for r in load_done(out, ["family", "n", "seed"]).values() if not r["error"]]
    if not rows:
        print("no finished rows yet")
        return
    last = f"ls_{max(marks):g}s"
    print(f"Gap = (method k - best lower bound) / lower bound, in %. Lower bound = ILP bound "
          f"(= optimum when the ILP finished). 'ILP opt' = graphs the ILP solved.")
    print(f"{'family':8s} {'n':>5s} {'graphs':>6s} {'ILP opt':>7s} {'GHCEVS':>7s} {'best-of':>7s} "
          + " ".join(f"{'LS ' + format(t, 'g') + 's':>7s}" for t in marks)
          + f" {'ILP best':>8s} {'t ILP':>7s}")
    for n in sorted({int(r["n"]) for r in rows}):
        for fam in sorted({r["family"] for r in rows}):
            R = [r for r in rows if r["family"] == fam and int(r["n"]) == n and r["ilp_lb"] != ""]
            if not R:
                continue
            lb = lambda r: max(float(r["ilp_lb"]), 1.0)
            gap = lambda col: st.mean(100 * (float(r[col]) - lb(r)) / lb(r) for r in R if r[col] != "")
            ilp_rows = [r for r in R if r["ilp"] != ""]
            print(f"{fam:8s} {n:5d} {len(R):6d} {sum(r['ilp_optimal'] == 'True' for r in R):7d} "
                  f"{gap('ghcevs'):7.1f} {gap('bo'):7.1f} "
                  + " ".join(f"{gap(f'ls_{t:g}s'):7.1f}" for t in marks)
                  + f" {gap('ilp') if ilp_rows else math.nan:8.1f} "
                  f"{max(float(r['t_ilp']) for r in ilp_rows) if ilp_rows else math.nan:7.0f}")
    errs = [r for r in load_done(out, ["family", "n", "seed"]).values() if r["error"]]
    if errs:
        print(f"{len(errs)} graphs failed; see the 'error' column in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/large_scaling.json")
    p.add_argument("--sizes", type=int, nargs="*", help="default: sizes in the config")
    p.add_argument("--families", nargs="*", help="default: all families in the config")
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p.add_argument("--workers", type=int, default=2, help="graphs solved in parallel (1 core each)")
    p.add_argument("--ilp-time", type=float, default=1800, help="ILP time limit per graph (s); 0 = skip ILP")
    p.add_argument("--ls-time", type=float, default=60, help="local search budget per graph (s)")
    p.add_argument("--ls-marks", type=float, nargs="*", default=[1, 10], help="extra LS checkpoints (s)")
    p.add_argument("--bo-n", type=int, default=10, help="best-of-N runs")
    p.add_argument("--bo-time", type=float, default=60, help="best-of-N time cap per graph (s)")
    p.add_argument("--out", default="results/large_scaling.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()

    be_gentle()
    cfg = json.loads((ROOT / a.config).read_text())
    out = ROOT / a.out
    marks = sorted(set(a.ls_marks) | {a.ls_time})
    if not a.summary_only:
        sizes = a.sizes or cfg["sizes"]
        fams = a.families or list(cfg["families"])
        done = load_done(out, ["family", "n", "seed"])
        todo = [(f, n, s, cfg, a) for n in sizes for f in fams for s in a.seeds
                if (f, str(n), str(s)) not in done]
        print(f"{len(done)} graphs already in {a.out}; {len(todo)} to run with {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(job, todo):
                append_row(out, normalise(r, marks))
                status = "ERROR" if r["error"] else (
                    f"ghcevs={r.get('ghcevs')} bo={r.get('bo')} ls={r.get(f'ls_{a.ls_time:g}s')} "
                    f"ilp={r.get('ilp')} ({'opt' if r.get('ilp_optimal') else 'not opt'}, lb={r.get('ilp_lb')})")
                print(f"{r['family']:8s} n={r['n']:5d} seed={r['seed']} {status} [{r['t_total']}s]", flush=True)
    summary(out, marks)


if __name__ == "__main__":
    main()
