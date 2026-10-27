"""Phase 4 scale test: big graphs where the exact solver fails [D64].

The claim is not "close to the optimum" (no proof exists on big dense
graphs, D63) but "better than the hand-made heuristics at the same time, on
graphs the exact solver cannot solve". Frozen CEVS method (D56): Version A,
wide mix, CPU inference with 1 thread; the 3 training seeds pace_wide_s0-2,
each as a 10-snapshot team (first 10 games plain, then 5% random, as in M3).

Graphs: ER 30%, planted overlapping clusters with noise, dense LFR; 200, 500,
1,000 nodes; 5 seeds each (configs/rl_scale.json). Per graph, all from GHCEVS
and with the SAME wall-clock budget b:
    greedy      10 different greedy players taking turns (D44)
    A_s0..A_s2  the learned teams of the 3 training seeds
    ils         our iterated local search;   bestofn   best-of-N GHCEVS
then the cover ILP (time + candidate cap): optimum, or the reason it failed.

Budget: b = 0.3 n s, unless the slowest player cannot finish min_full_games
games of 2n steps in it; then b = min_full_games * 2n * (slowest step time),
capped at max_budget. Step times come from a probe on the first seed of each
(family, n), run first (--probe, results/scale_probe.csv). A (family, n) whose
GHCEVS takes longer than max_ghcevs_seconds, or whose probe times out, or
where even max_budget gives no full game, is dropped and listed as such.

Run:  python3 -u -m experiments.eval_scale --probe        (step times, budgets)
      python3 -u -m experiments.eval_scale                (all graphs, resumable)
      python3 -u -m experiments.eval_scale --summary-only
      python3 -u -m experiments.eval_scale --smoke        (small end-to-end check, n=100)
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
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, be_gentle, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from src.exact.cover_ilp import solve_cover
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search
from src.rl.dqn import LearnedPolicy
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_time

KEYS = ["family", "n", "seed"]
PROBE_COLS = KEYS + ["m", "density", "t_ghcevs", "t_reset", "greedy_ms", "learned_ms", "budget", "dropped", "error"]
PROBE = ROOT / "results/scale_probe.csv"
CFG, AGENTS = None, None          # set per worker by _init


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def build(cfg, fam, n, seed):
    G = from_config({"families": cfg["families"]}, fam, n, seed).graph
    return nx.convert_node_labels_to_integers(G)


def _init(cfg):
    """Worker start: low priority, 1 torch thread, the 3 learned teams on the CPU."""
    global CFG, AGENTS
    be_gentle()
    torch.set_num_threads(cfg["threads"])
    CFG = cfg
    name = json.loads((ROOT / cfg["arm"]).read_text())["name"]
    loaded = load_agents([f"{cfg['arm']}:{name}_s{s}" for s in cfg["seeds"]], "cpu", cfg["ensemble"])
    AGENTS = {f"A_s{s}": a for s, a in zip(cfg["seeds"], loaded.values())}


def cols(cfg):
    """Fixed CSV columns (append_row takes the header from the first row)."""
    players = ["greedy"] + [f"A_s{s}" for s in cfg["seeds"]]
    return KEYS + ["budget", "m", "density", "ghcevs", "t_ghcevs"] + \
        [f"{c}{x}" for c in players for x in ("", "_games", "_steps")] + \
        ["ils", "bestofn", "bestofn_runs", "t_bestofn", "ilp", "ilp_optimal", "ilp_status", "t_ilp",
         "best_known", "error", "t_total"]


def makers():
    out = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i)}
    for name, (_, snaps) in AGENTS.items():
        out[name] = lambda i, s=snaps: LearnedPolicy(s[i % len(s)], eps=0.0 if i < len(s) else 0.05)
    return out


def ms_per_step(G, policy, start, steps):
    env = SplitEnv(G, episode_factor=CFG["episode_factor"], start_clusters=start, seed=0)
    t0 = time.perf_counter()
    obs = env.reset()
    t_reset = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(steps):
        r = env.step(policy.act(obs))
        obs = r.obs
        if r.done:
            break
    return 1000 * (time.perf_counter() - t0) / steps, t_reset


# -- probe ----------------------------------------------------------------------
def probe_job(spec):
    fam, n, seed = spec
    row = dict(family=fam, n=n, seed=seed, error="")
    try:
        G = build(CFG, fam, n, seed)
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        t0 = time.perf_counter()
        start = ghcevs(G).clusters
        row["t_ghcevs"] = round(time.perf_counter() - t0, 1)
        g_ms, t_reset = ms_per_step(G, GreedyPolicy(seed=0), start, CFG["probe_steps"])
        l_ms, _ = ms_per_step(G, LearnedPolicy(next(iter(AGENTS.values()))[0]), start, CFG["probe_steps"])
        row.update(t_reset=round(t_reset, 1), greedy_ms=round(g_ms, 1), learned_ms=round(l_ms, 1))
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
    return row


def budget_of(p, cfg):
    """(budget in s, '') or (None, reason) for one probe row [D64 budget rule]."""
    n = int(p["n"])
    if p.get("error"):
        return None, "probe failed: " + p["error"][-120:]
    if float(p["t_ghcevs"]) > cfg["max_ghcevs_seconds"]:
        return None, f"GHCEVS took {p['t_ghcevs']} s"
    step = max(float(p["greedy_ms"]), float(p["learned_ms"])) / 1000
    need = cfg["min_full_games"] * cfg["episode_factor"] * n * step
    b = max(cfg["time_budget_per_node"] * n, need)
    if b > cfg["max_budget"]:
        if cfg["episode_factor"] * n * step > cfg["max_budget"]:
            return None, f"one game needs {cfg['episode_factor'] * n * step:.0f} s > max_budget"
        b = cfg["max_budget"]
    return round(b), ""


def run_probe(cfg, workers):
    specs = [(f, n, cfg["graph_seeds"][0]) for n in cfg["sizes"] for f in cfg["families"]]
    rows = {}
    pool = Pool(workers, initializer=_init, initargs=(cfg,))
    jobs = {s: pool.apply_async(probe_job, (s,)) for s in specs}
    t_end = time.perf_counter() + cfg["probe_timeout"]
    for s, j in jobs.items():
        try:
            rows[s] = j.get(timeout=max(1, t_end - time.perf_counter()))
        except multiprocessing.TimeoutError:
            rows[s] = dict(family=s[0], n=s[1], seed=s[2], error=f"probe timed out after {cfg['probe_timeout']} s")
        r = rows[s]
        log(f"probe {s[0]} n={s[1]}: " + (r["error"][-160:] if r["error"] else
            f"m={r['m']} density {r['density']}, GHCEVS {r['t_ghcevs']} s, reset {r['t_reset']} s, "
            f"greedy {r['greedy_ms']} ms/step, learned {r['learned_ms']} ms/step"))
    pool.terminate()
    PROBE.unlink(missing_ok=True)
    for s in specs:
        b, why = budget_of(rows[s], cfg)
        rows[s].update(budget=b if b else "", dropped=why)
        append_row(PROBE, {c: rows[s].get(c, "") for c in PROBE_COLS})
    print_plan(cfg, workers)


def plan(cfg):
    """{(family, n): budget} for the groups the probe kept, and {(family, n): reason} for the others."""
    if not PROBE.exists():
        raise SystemExit("run --probe first")
    keep, drop = {}, {}
    for p in csv.DictReader(open(PROBE)):
        key = (p["family"], int(p["n"]))
        if p["dropped"]:
            drop[key] = p["dropped"]
        else:
            keep[key] = int(p["budget"])
    return keep, drop


def print_plan(cfg, workers):
    keep, drop = plan(cfg)
    methods = 4 + len(cfg["seeds"])
    total = sum(len(cfg["graph_seeds"]) * (methods * b + cfg["ilp_time_limit"] + 60) for b in keep.values())
    print("\nPlan (budget per method per graph):")
    for (f, n), b in sorted(keep.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  {f:14s} n={n:5d}  {b:5d} s" + ("" if b == round(cfg['time_budget_per_node'] * n) else "  (raised, D64)"))
    for (f, n), why in sorted(drop.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  {f:14s} n={n:5d}  DROPPED: {why}")
    print(f"About {total / 3600 / workers:.1f} h with {workers} workers.", flush=True)


# -- main run -------------------------------------------------------------------
def job(args):
    (fam, n, seed), b = args
    row = dict(family=fam, n=n, seed=seed, budget=b, error="")
    t1 = time.perf_counter()
    try:
        G = build(CFG, fam, n, seed)
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        t0 = time.perf_counter()
        start = ghcevs(G).clusters
        row.update(ghcevs=cevs_cost(G, start), t_ghcevs=round(time.perf_counter() - t0, 1))
        for name, make in makers().items():
            k, _, games, steps = play_time(G, make, start, b, CFG["episode_factor"])
            row[name], row[f"{name}_games"], row[f"{name}_steps"] = k, games, steps
        row["ils"] = local_search(G, start, time_budget=b, seed=0).k
        t0 = time.perf_counter()
        bo, runs = best_of_n(G, n=10 ** 6, seed=0, time_budget=b)
        row.update(bestofn=bo.k, bestofn_runs=runs, t_bestofn=round(time.perf_counter() - t0, 1))
        t0 = time.perf_counter()
        try:
            ex = solve_cover(G, time_limit=CFG["ilp_time_limit"], max_candidates=CFG["ilp_max_candidates"])
            row.update(ilp=ex.k if ex.k is not None else "", ilp_optimal=ex.optimal,
                       ilp_status=("optimal" if ex.optimal else ("feasible, not proven" if ex.k is not None
                                                                 else "no solution in time")))
        except (RuntimeError, MemoryError) as e:
            row.update(ilp="", ilp_optimal=False, ilp_status=str(e)[:80])
        row["t_ilp"] = round(time.perf_counter() - t0, 1)
        ks = [row[c] for c in ["ghcevs", *makers(), "ils", "bestofn", "ilp"] if row.get(c) not in ("", None)]
        row["best_known"] = min(ks)
        if row["ilp_optimal"]:
            assert row["ilp"] == row["best_known"], "a heuristic beat the proven optimum"
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
    row["t_total"] = round(time.perf_counter() - t1, 1)
    return {c: row.get(c, "") for c in cols(CFG)}


def run_main(cfg, out, workers, limit=None):
    keep, drop = plan(cfg)
    for (f, n), why in drop.items():
        log(f"dropped {f} n={n}: {why}")
    done = load_done(out, KEYS)
    todo = [((f, n, s), keep[f, n]) for s in cfg["graph_seeds"] for n in cfg["sizes"] for f in cfg["families"]
            if (f, n) in keep and (f, str(n), str(s)) not in done]
    todo = todo[:limit] if limit else todo
    todo.sort(key=lambda x: -x[1])                    # longest first, so the end is not one slow graph
    log(f"{len(done)} graphs done, {len(todo)} to go, {workers} workers")
    t0, finished = time.perf_counter(), 0
    with Pool(workers, initializer=_init, initargs=(cfg,), maxtasksperchild=1) as pool:
        it = pool.imap_unordered(job, todo)
        while finished < len(todo):
            try:
                r = it.next(timeout=600)
            except multiprocessing.TimeoutError:
                log(f"... {finished}/{len(todo)} graphs done, {int(time.perf_counter() - t0) // 60} min elapsed")
                continue
            finished += 1
            append_row(out, r)
            teams = [f"A_s{s}" for s in cfg["seeds"]]
            msg = ("ERROR " + r["error"][-200:]) if r["error"] else (
                f"best {r['best_known']} | GHCEVS {r['ghcevs']} greedy {r['greedy']} "
                + " ".join(f"{c} {r[c]}" for c in teams)
                + f" ils {r['ils']} bestofn {r['bestofn']} | ILP: {r['ilp_status']}")
            log(f"DONE {finished}/{len(todo)} {r['family']} n={r['n']} seed={r['seed']} (b={r['budget']} s): "
                f"{msg} [{r['t_total']:.0f} s]")


# -- summary --------------------------------------------------------------------
def paired(x, y):
    x, y = np.array(x, float), np.array(y, float)
    w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
    try:
        p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
    except ValueError:
        p = float("nan")
    return w, t, l, p


def summary(cfg, out):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    teams = [f"A_s{s}" for s in cfg["seeds"]]
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    team = lambda r: st.mean(gap(r, c) for c in teams)        # learned = mean over the 3 training seeds
    cols = ["ghcevs", "greedy", *teams, "ils", "bestofn"]
    groups = sorted({(r["family"], int(r["n"])) for r in rows}, key=lambda g: (g[1], g[0]))
    sel = lambda g: rows if g == "ALL" else [r for r in rows if (r["family"], int(r["n"])) == g or
                                             (isinstance(g, int) and int(r["n"]) == g)]
    label = lambda g: g if isinstance(g, str) else (f"all n={g}" if isinstance(g, int) else f"{g[0]} n={g[1]}")
    sizes = sorted({int(r["n"]) for r in rows})
    out_rows = []
    print("\n% above the best answer found on that graph (mean; lower is better). Same time b for every method.")
    print(f"{'graphs':22s} {'#':>2s} {'b (s)':>6s} " + " ".join(f"{c:>8s}" for c in cols) +
          f" {'learned':>8s} {'ILP opt':>8s}")
    for g in groups + sizes + ["ALL"]:
        R = sel(g)
        means = {c: st.mean(gap(r, c) for r in R) for c in cols}
        means["learned"] = st.mean(team(r) for r in R)
        opt = sum(r["ilp_optimal"] == "True" for r in R)
        b = "/".join(sorted({r["budget"] for r in R}, key=int))
        print(f"{label(g):22s} {len(R):2d} {b:>6s} " + " ".join(f"{means[c]:8.2f}" for c in cols) +
              f" {means['learned']:8.2f} {opt:4d}/{len(R):<3d}")
        out_rows.append(dict(kind="gap", group=label(g), graphs=len(R), ilp_optimal=opt,
                             **{c: round(v, 3) for c, v in means.items()}))
    print("\nLearned team (mean over training seeds) vs each baseline: wins/ties/losses, Wilcoxon p")
    for g in groups + sizes + ["ALL"]:
        R = sel(g)
        parts = []
        for o in ["greedy", "ils", "bestofn", "ghcevs"]:
            w, t, l, p = paired([team(r) for r in R], [gap(r, o) for r in R])
            parts.append(f"vs {o} {w}/{t}/{l} p={p:.2g}")
            out_rows.append(dict(kind="pair", group=label(g), a="learned", b=o, wins=w, ties=t, losses=l, p=round(p, 6)))
        print(f"  {label(g):22s} " + " | ".join(parts))
    print("\nPer training seed vs greedy (all graphs):")
    for c in teams:
        w, t, l, p = paired([gap(r, c) for r in rows], [gap(r, "greedy") for r in rows])
        print(f"  {c}: {w}/{t}/{l} p={p:.3g}")
        out_rows.append(dict(kind="pair_seed", group="ALL", a=c, b="greedy", wins=w, ties=t, losses=l, p=round(p, 6)))
    opt = [r for r in rows if r["ilp_optimal"] == "True"]
    if opt:
        print(f"\nWhere the ILP proved the optimum ({len(opt)} graphs): % above the OPTIMUM, "
              + ", ".join(f"{c} {st.mean(gap(r, c) for r in opt):.2f}" for c in ["greedy", "ils", "bestofn"])
              + f", learned {st.mean(team(r) for r in opt):.2f}")
    print("\nExact ILP outcome by size:")
    for n in sizes:
        R = [r for r in rows if int(r["n"]) == n]
        counts = {}
        for r in R:
            counts[r["ilp_status"]] = counts.get(r["ilp_status"], 0) + 1
        print(f"  n={n}: " + "; ".join(f"{v}x {k}" for k, v in sorted(counts.items(), key=lambda x: -x[1])))
    print("\nGames played in b (mean): " + ", ".join(
        f"{c} {st.mean(float(r[c + '_games']) for r in rows):.1f}" for c in ["greedy", *teams]))
    summ = out.with_name(out.stem + "_summary.csv")
    summ.unlink(missing_ok=True)
    for r in out_rows:
        append_row(summ, r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_scale.json")
    p.add_argument("--probe", action="store_true", help="step times and budgets per (family, n)")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="small end-to-end check (n=100, short budgets)")
    p.add_argument("--workers", type=int)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    workers = a.workers or int(os.environ.get("WORKERS", cfg["workers"]))
    out = ROOT / f"results/{cfg['name']}_eval.csv"
    if a.smoke:
        global PROBE
        cfg.update(sizes=[100], graph_seeds=[400], time_budget_per_node=0.05, probe_steps=10, ilp_time_limit=30,
                   name="scale_smoke")
        PROBE = ROOT / "results/scale_smoke_probe.csv"
        out = ROOT / "results/scale_smoke_eval.csv"
        out.unlink(missing_ok=True)
        run_probe(cfg, workers)
        run_main(cfg, out, workers)
        summary(cfg, out)
        rows = [r for r in csv.DictReader(open(out))]
        assert rows and not any(r["error"] for r in rows), [r["error"] for r in rows]
        for f in (out, PROBE, out.with_name(out.stem + "_summary.csv")):
            f.unlink(missing_ok=True)
        print("SMOKE PASSED")
        return
    if a.probe:
        run_probe(cfg, workers)
        return
    if not a.summary_only:
        run_main(cfg, out, workers, a.limit)
    summary(cfg, out)


if __name__ == "__main__":
    main()
