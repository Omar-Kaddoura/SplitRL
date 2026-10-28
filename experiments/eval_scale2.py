"""Scale test, take 2 [D66].

The first run (D64, eval_scale.py) set its budget from a 50-step probe; under
real load steps were ~2.5x slower, so no method finished one game on 500-1,000
nodes and the 10-snapshot teams never played. Here every number comes from
full games, measured in the same job:

Part A (200, 300 nodes; ER 30%, planted with noise, dense LFR):
  equal steps  one full game of 2n steps each: greedy_h1, A_s<seed>_h1 (best.pt);
               wall-clock time of each game recorded (*_sec)
  equal time   b = max(0.3 n, min_full_games x the slowest of those games),
               capped at max_budget: greedy team (D44), the 3 learned teams,
               local search (ils); games played recorded
  exact        cover ILP, 300 s for listing + solving (D64 fix): optimum or why not
Part B (500 nodes; ER 30%, dense LFR): equal steps only, one full game each, no
  clock; local search gets the time of greedy's game (ils_at_greedy).
Same frozen agents, generators and graph seeds as eval_scale.py. Best-of-N is
left out (6-23% above best in D64, far behind every other method).

Run: python3 -u -m experiments.eval_scale2 [--part A|B|all] [--summary-only] [--smoke]
"""
import argparse
import csv
import json
import multiprocessing
import os
import statistics as st
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

import networkx as nx

import experiments.eval_scale as es
from experiments.common import ROOT, append_row, load_done
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps, play_time

KEYS = ["part", "family", "n", "seed"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def players(scfg):
    return ["greedy"] + [f"A_s{s}" for s in scfg["seeds"]]


def cols(scfg):
    p = players(scfg)
    return KEYS + ["m", "density", "ghcevs", "t_ghcevs"] + [f"{c}_h1{x}" for c in p for x in ("", "_sec")] + \
        ["ils_at_greedy", "budget"] + [f"{c}_t{x}" for c in p for x in ("", "_games", "_steps")] + \
        ["ils_t", "ilp", "ilp_optimal", "ilp_status", "t_ilp", "best_known", "error", "t_total"]


def job(args):
    (part, fam, n, seed), cfg, pcfg = args
    scfg = es.CFG
    row = dict(part=part, family=fam, n=n, seed=seed, error="")
    t1 = time.perf_counter()
    try:
        ef = scfg["episode_factor"]
        G = es.build(scfg, fam, n, seed)
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        t0 = time.perf_counter()
        start = ghcevs(G).clusters
        row.update(ghcevs=cevs_cost(G, start), t_ghcevs=round(time.perf_counter() - t0, 1))
        pols = {"greedy": GreedyPolicy(seed=0), **{a: LearnedPolicy(best) for a, (best, _) in es.AGENTS.items()}}
        for c, pol in pols.items():                                   # equal steps: one full game each
            t0 = time.perf_counter()
            row[f"{c}_h1"] = play_steps(G, pol, start, ef)[0]
            row[f"{c}_h1_sec"] = round(time.perf_counter() - t0, 1)
        row["ils_at_greedy"] = local_search(G, start, time_budget=row["greedy_h1_sec"], seed=0).k
        if pcfg["equal_time"]:
            slowest = max(row[f"{c}_h1_sec"] for c in pols)
            b = min(cfg["max_budget"], max(cfg["time_budget_per_node"] * n, cfg["min_full_games"] * slowest))
            row["budget"] = round(b)
            for c, make in es.makers().items():
                k, _, games, steps = play_time(G, make, start, b, ef)
                row[f"{c}_t"], row[f"{c}_t_games"], row[f"{c}_t_steps"] = k, games, steps
            row["ils_t"] = local_search(G, start, time_budget=b, seed=0).k
        if pcfg["ilp"]:
            t0 = time.perf_counter()
            try:
                ex = solve_cover(G, time_limit=scfg["ilp_time_limit"], max_candidates=scfg["ilp_max_candidates"])
                row.update(ilp=ex.k if ex.k is not None else "", ilp_optimal=ex.optimal,
                           ilp_status="optimal" if ex.optimal else ("feasible, not proven" if ex.k is not None
                                                                    else "no solution in time"))
            except (RuntimeError, MemoryError) as e:
                row.update(ilp="", ilp_optimal=False, ilp_status=str(e)[:80])
            row["t_ilp"] = round(time.perf_counter() - t0, 1)
        ks = [v for c, v in row.items() if isinstance(v, int) and not isinstance(v, bool)
              and c not in ("n", "seed", "m", "budget") and not c.endswith(("_games", "_steps"))]
        row["best_known"] = min(ks)
        if row.get("ilp_optimal") is True:
            assert row["ilp"] == row["best_known"], "a heuristic beat the proven optimum"
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
    row["t_total"] = round(time.perf_counter() - t1, 1)
    return {c: row.get(c, "") for c in cols(scfg)}


def items(cfg, parts):
    out = []
    for part in parts:
        pc = cfg["parts"][part]
        for n, seeds in pc["sizes"].items():
            out += [(part, f, int(n), s) for s in seeds for f in pc["families"]]
    return out


def run(cfg, scfg, parts, out, workers):
    done = load_done(out, KEYS)
    todo = [x for x in items(cfg, parts) if tuple(map(str, x)) not in done]
    todo.sort(key=lambda x: -x[2])                     # biggest first, so the end is not one slow graph
    log(f"{len(done)} graphs done, {len(todo)} to go, {workers} workers")
    t0, finished = time.perf_counter(), 0
    with Pool(workers, initializer=es._init, initargs=(scfg,), maxtasksperchild=1) as pool:
        it = pool.imap_unordered(job, [(x, cfg, cfg["parts"][x[0]]) for x in todo])
        while finished < len(todo):
            try:
                r = it.next(timeout=900)
            except multiprocessing.TimeoutError:
                log(f"... {finished}/{len(todo)} graphs done, {int(time.perf_counter() - t0) // 60} min elapsed")
                continue
            finished += 1
            append_row(out, r)
            if r["error"]:
                msg = "ERROR " + r["error"][-200:]
            else:
                msg = (f"best {r['best_known']} | steps: " + " ".join(f"{c} {r[c + '_h1']} ({r[c + '_h1_sec']} s)"
                                                                     for c in players(scfg))
                       + f" ils@greedy {r['ils_at_greedy']}")
                if r["budget"]:
                    msg += (f" | time b={r['budget']} s: " + " ".join(f"{c} {r[c + '_t']} ({r[c + '_t_games']}g)"
                                                                    for c in players(scfg))
                            + f" ils {r['ils_t']} | ILP: {r['ilp_status']}")
            log(f"DONE {finished}/{len(todo)} part {r['part']} {r['family']} n={r['n']} seed={r['seed']}: {msg} "
                f"[{float(r['t_total']):.0f} s]")


def summary(cfg, scfg, out):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    teams = [f"A_s{s}" for s in scfg["seeds"]]
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    learned = lambda r, tag: st.mean(gap(r, f"{c}_{tag}") for c in teams)
    out_rows = []
    groups = sorted({(r["part"], r["family"], int(r["n"])) for r in rows}, key=lambda g: (g[2], g[1]))
    sizes = sorted({int(r["n"]) for r in rows})
    sel = lambda g: [r for r in rows if (r["part"], r["family"], int(r["n"])) == g] if isinstance(g, tuple) \
        else [r for r in rows if int(r["n"]) == g]
    name = lambda g: f"{g[1]} n={g[2]}" if isinstance(g, tuple) else f"all n={g}"
    for tag, what, base in [("h1", "EQUAL STEPS (one full game each)", ["ghcevs", "greedy_h1", "ils_at_greedy"]),
                            ("t", "EQUAL TIME (b from full games, >= 3 games for the slowest)", ["greedy_t", "ils_t"])]:
        R0 = [r for r in rows if tag == "h1" or r["budget"]]
        if not R0:
            continue
        print(f"\n{what}: % above the best answer (mean; lower is better); learned = mean of the 3 training seeds")
        cs = base + [f"{c}_{tag}" for c in teams]
        print(f"{'graphs':22s} {'#':>2s} " + " ".join(f"{c:>13s}" for c in cs) + f" {'learned':>8s}  learned vs greedy (w/t/l, p)")
        for g in groups + sizes:
            R = [r for r in sel(g) if r in R0]
            if not R:
                continue
            m = {c: st.mean(gap(r, c) for r in R) for c in cs}
            m["learned"] = st.mean(learned(r, tag) for r in R)
            w, t, l, p = es.paired([learned(r, tag) for r in R], [gap(r, f"greedy_{tag}") for r in R])
            print(f"{name(g):22s} {len(R):2d} " + " ".join(f"{m[c]:13.2f}" for c in cs) +
                  f" {m['learned']:8.2f}  {w}/{t}/{l} p={p:.2g}")
            out_rows.append(dict(kind=tag, group=name(g), graphs=len(R), wins=w, ties=t, losses=l, p=round(p, 6),
                                 **{c: round(v, 3) for c, v in m.items()}))
    A = [r for r in rows if r["budget"]]
    if A:
        print("\nGames played in b (mean): " + ", ".join(
            f"{c} {st.mean(float(r[c + '_t_games']) for r in A):.1f}" for c in ["greedy", *teams]))
        print("Seconds per full game (mean, equal steps): " + ", ".join(
            f"{c} {st.mean(float(r[c + '_h1_sec']) for r in rows):.0f}" for c in ["greedy", *teams]))
        opt = [r for r in A if r["ilp_optimal"] == "True"]
        print(f"ILP proved the optimum on {len(opt)}/{len(A)} part-A graphs" + (
            ": % above the optimum, " + ", ".join(f"{c} {st.mean(gap(r, c) for r in opt):.2f}"
                                                for c in ["greedy_t", "ils_t"])
            + f", learned {st.mean(learned(r, 't') for r in opt):.2f}" if opt else ""))
    summ = out.with_name(out.stem.replace("_eval", "") + "_summary.csv")
    summ.unlink(missing_ok=True)
    for r in out_rows:
        append_row(summ, r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_scale2.json")
    p.add_argument("--part", choices=["A", "B", "all"], default="all")
    p.add_argument("--workers", type=int)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="2 small graphs, both parts, short budgets")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    scfg = json.loads((ROOT / cfg["scale_config"]).read_text())
    workers = a.workers or int(os.environ.get("WORKERS", cfg["workers"]))
    parts = ["A", "B"] if a.part == "all" else [a.part]
    out = ROOT / f"results/{cfg['name']}_eval.csv"
    if a.smoke:
        cfg["parts"] = {"A": dict(cfg["parts"]["A"], sizes={"60": [400]}, families=["planted_noisy"]),
                        "B": dict(cfg["parts"]["B"], sizes={"60": [400]}, families=["er30"])}
        cfg.update(time_budget_per_node=0.05, max_budget=30)
        scfg.update(ilp_time_limit=20)
        out = ROOT / "results/scale2_smoke_eval.csv"
        out.unlink(missing_ok=True)
        run(cfg, scfg, ["A", "B"], out, workers)
        summary(cfg, scfg, out)
        rows = list(csv.DictReader(open(out)))
        assert len(rows) == 2 and not any(r["error"] for r in rows), [r["error"] for r in rows]
        a_row = next(r for r in rows if r["part"] == "A")
        # b = 3 x the slowest best.pt game; team snapshots can be a bit slower, so allow one game less
        assert all(int(a_row[f"{c}_t_games"]) >= cfg["min_full_games"] - 1 or float(a_row["budget"]) >= cfg["max_budget"]
                   for c in players(scfg)), "a player got far fewer games than the budget rule intends"
        for f in (out, out.with_name("scale2_smoke_summary.csv")):
            f.unlink(missing_ok=True)
        print("SMOKE PASSED")
        return
    if not a.summary_only:
        run(cfg, scfg, parts, out, workers)
    summary(cfg, scfg, out)


if __name__ == "__main__":
    main()
