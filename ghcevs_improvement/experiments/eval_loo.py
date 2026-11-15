"""Leave-one-type-out: does the agent work on a graph type it never saw? [D65]

Agents (configs/rl_loo_eval.json): wide_s<seed> = pace_wide (trained on all six
types: ER, planted, BA, WS, LFR, PACE) and loo_<type>_s<seed> = the same
recipe WITHOUT that type in training and validation (configs/rl_loo_<type>.json).
All on the CPU with 1 thread. Every agent plays every test graph (full grid):
per type 5 new seeds at 40 nodes (training size) and 100 nodes, plus the 31
PACE test graphs. Per graph, all from GHCEVS:
    equal steps  one game of 2n steps: greedy_h1, <agent>_h1 (best.pt)
    equal time   0.3 n s: greedy team (10 different players, D44), each agent's
                 10-snapshot team (<agent>_t), our local search (ils_t)
Reference: best answer of any method on that graph.

Primary endpoint (stated before the run): on each type's graphs, loo_<type>
(team, equal time, mean over seeds) vs the greedy team. Secondary: loo_<type>
vs wide (the cost of never seeing the type) and the full grid.
Equal time is wall-clock: run this alone (no training). One graph per worker;
all methods of a graph run in the same worker.
Run: python3 -u -m experiments.eval_loo [--seeds 0 1 2] [--out loo] [--limit N]
         [--allow-unfinished] [--summary-only]
"""
import argparse
import json
import multiprocessing
import os
import statistics as st
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

import networkx as nx
import torch

from experiments.common import ROOT, append_row, be_gentle, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from experiments.eval_pace import check_finished, paired
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.generators.pace import load_split, pace_graph
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps, play_time

KEYS = ["family", "n", "seed"]
CFG, SEEDS, AGENTS = None, None, None          # set per worker by _init


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def arms(cfg):
    """{'wide': 'configs/rl_pace_wide.json', 'loo_er': 'configs/rl_loo_er.json', ...}"""
    return {"wide": cfg["wide"], **{f"loo_{t}": f"configs/rl_loo_{t}.json" for t in cfg["types"]}}


def specs(cfg, seeds):
    """{'wide_s0': 'configs/rl_pace_wide.json:pace_wide_s0', 'loo_er_s0': ..., ...}"""
    out = {}
    for arm, path in arms(cfg).items():
        name = json.loads((ROOT / path).read_text())["name"]
        out.update({f"{arm}_s{s}": f"{path}:{name}_s{s}" for s in seeds})
    return out


def type_of(fam):
    return "pace" if fam.startswith("pace:") else fam


def test_graphs(cfg):
    """(family, n, seed, build); seed-major so a partial run covers every type."""
    items = [(fam, n, s, lambda f=fam, n=n, s=s: nx.convert_node_labels_to_integers(
                 from_config({"families": cfg["families"]}, f, n, s).graph))
             for s in cfg["graph_seeds"] for n in cfg["sizes"] for fam in cfg["families"]]
    for name in load_split()[cfg["pace_part"]]:
        G = pace_graph(name)
        items.append(("pace:" + name, G.number_of_nodes(), 0, lambda G=G: G.copy()))
    return items


def _init(cfg, seeds):
    global CFG, SEEDS, AGENTS
    be_gentle()
    torch.set_num_threads(cfg["threads"])
    CFG, SEEDS = cfg, seeds
    sp = specs(cfg, seeds)
    loaded = load_agents(list(sp.values()), "cpu", cfg["ensemble"])
    AGENTS = dict(zip(sp, loaded.values()))


def cols(cfg, seeds):
    ag = list(specs(cfg, seeds))
    return KEYS + ["m", "density", "ghcevs", "greedy_h1"] + [f"{a}_h1" for a in ag] + \
        ["greedy_t", "greedy_t_games"] + [f"{a}{x}" for a in ag for x in ("_t", "_t_games")] + \
        ["ils_t", "best_known", "error", "t_total"]


def job(item):
    fam, n, seed = item
    row = dict(family=fam, n=n, seed=seed, error="")
    t1 = time.perf_counter()
    try:
        build = next(b for f, nn, s, b in test_graphs(CFG) if (f, nn, s) == (fam, n, seed))
        G = build()
        ef, b = CFG["episode_factor"], CFG["time_budget_per_node"] * G.number_of_nodes()
        row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
        start = ghcevs(G).clusters
        row["ghcevs"] = cevs_cost(G, start)
        row["greedy_h1"] = play_steps(G, GreedyPolicy(seed=0), start, ef, seed=0)[0]
        for a, (best, _) in AGENTS.items():
            row[f"{a}_h1"] = play_steps(G, LearnedPolicy(best), start, ef)[0]
        makers = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i)}
        for a, (_, snaps) in AGENTS.items():
            makers[a] = lambda i, s=snaps: LearnedPolicy(s[i % len(s)], eps=0.0 if i < len(s) else 0.05)
        for a, make in makers.items():
            k, _, games, _ = play_time(G, make, start, b, ef)
            row[f"{a}_t"], row[f"{a}_t_games"] = k, games
        row["ils_t"] = local_search(G, start, time_budget=b, seed=0).k
        row["best_known"] = min(v for c, v in row.items()
                                if c in ("ghcevs", "ils_t") or (c.endswith(("_h1", "_t")) and isinstance(v, int)))
    except Exception:
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
    row["t_total"] = round(time.perf_counter() - t1, 1)
    return {c: row.get(c, "") for c in cols(CFG, SEEDS)}


def run(cfg, seeds, out, workers, limit):
    done = load_done(out, KEYS)
    todo = [(f, n, s) for f, n, s, _ in test_graphs(cfg) if (f, str(n), str(s)) not in done]
    todo = todo[:limit] if limit else todo
    log(f"{len(done)} graphs done, {len(todo)} to go, {workers} workers, agents: {', '.join(specs(cfg, seeds))}")
    t0, finished = time.perf_counter(), 0
    with Pool(workers, initializer=_init, initargs=(cfg, seeds), maxtasksperchild=1) as pool:
        it = pool.imap_unordered(job, todo)
        while finished < len(todo):
            try:
                r = it.next(timeout=600)
            except multiprocessing.TimeoutError:
                log(f"... {finished}/{len(todo)} graphs done, {int(time.perf_counter() - t0) // 60} min elapsed")
                continue
            finished += 1
            append_row(out, r)
            t = type_of(r["family"])
            msg = ("ERROR " + r["error"][-200:]) if r["error"] else (
                f"best {r['best_known']} | equal time: greedy {r['greedy_t']} "
                + " ".join(f"wide_s{s} {r[f'wide_s{s}_t']} loo_{t}_s{s} {r[f'loo_{t}_s{s}_t']}" for s in seeds))
            eta = (time.perf_counter() - t0) / finished * (len(todo) - finished)
            log(f"DONE {finished}/{len(todo)} {r['family']} n={r['n']} seed={r['seed']}: {msg} "
                f"[{r['t_total']:.0f} s; about {eta / 3600:.1f} h left]")


def summary(cfg, out):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    seeds = sorted({int(c.split("_s")[-1].split("_")[0]) for c in rows[0] if c.startswith("wide_s") and c.endswith("_h1")})
    label = f"EXPLORATORY: single training seed ({seeds[0]})" if len(seeds) == 1 else f"training seeds {seeds}"
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    arm_gap = lambda r, arm, tag: st.mean(gap(r, f"{arm}_s{s}_{tag}") for s in seeds)
    types = cfg["types"]
    by_type = {t: [r for r in rows if type_of(r["family"]) == t] for t in types}
    out_rows = []
    for tag, what in [("t", "EQUAL TIME (0.3 n s, teams)"), ("h1", "EQUAL STEPS (one game, best.pt)")]:
        print(f"\n{what}; {label}. % above the best answer (mean over graphs and seeds; lower is better).")
        print("Rows = model, columns = test graph type. [x] = the model never saw this type.")
        print(f"{'model':12s} " + " ".join(f"{t:>9s}" for t in types))
        for arm in ["greedy", *arms(cfg)]:
            cells = []
            for t in types:
                R = by_type[t]
                if not R:
                    cells.append(f"{'-':>9s}"); continue
                v = st.mean(gap(r, f"greedy_{tag}") if arm == "greedy" else arm_gap(r, arm, tag) for r in R)
                cells.append(f"[{v:6.2f}]".rjust(9) if arm == f"loo_{t}" else f"{v:9.2f}")
                out_rows.append(dict(kind=f"grid_{tag}", model=arm, test_type=t, graphs=len(R), gap=round(v, 3)))
            print(f"{arm:12s} " + " ".join(cells))
        print(f"\nModel that never saw the type, on that type ({what}): wins/ties/losses, Wilcoxon p")
        for t in types:
            R = by_type[t]
            if not R:
                continue
            parts = []
            for other in ["greedy", "wide"]:
                ref = [gap(r, f"greedy_{tag}") if other == "greedy" else arm_gap(r, "wide", tag) for r in R]
                w, ti, l, p = paired([arm_gap(r, f"loo_{t}", tag) for r in R], ref)
                parts.append(f"vs {other} {w}/{ti}/{l} p={p:.2g}")
                out_rows.append(dict(kind=f"heldout_{tag}", model=f"loo_{t}", test_type=t, b=other, graphs=len(R),
                                     wins=w, ties=ti, losses=l, p=round(p, 6)))
            print(f"  loo_{t:8s} on {t:8s} ({len(R):2d} graphs): " + " | ".join(parts))
    print("\nHeld-out type by size (equal time): % above best, never-saw-it model / wide / greedy")
    for t in types:
        for n in sorted({int(r["n"]) for r in by_type[t]}) if t != "pace" else ["all"]:
            R = [r for r in by_type[t] if n == "all" or int(r["n"]) == n]
            print(f"  {t:8s} n={n!s:4s}: loo {st.mean(arm_gap(r, f'loo_{t}', 't') for r in R):6.2f}  "
                  f"wide {st.mean(arm_gap(r, 'wide', 't') for r in R):6.2f}  "
                  f"greedy {st.mean(gap(r, 'greedy_t') for r in R):6.2f}  ils {st.mean(gap(r, 'ils_t') for r in R):6.2f}")
    summ = out.with_name(out.stem.replace("_eval", "") + "_summary.csv")
    summ.unlink(missing_ok=True)
    for r in out_rows:
        append_row(summ, r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_loo_eval.json")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--out", help="output name (default from config)")
    p.add_argument("--workers", type=int)
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    p.add_argument("--allow-unfinished", action="store_true", help="smoke test: agents need not be fully trained")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    seeds = a.seeds or cfg["seeds"]
    workers = a.workers or int(os.environ.get("WORKERS", cfg["workers"]))
    out = ROOT / f"results/{a.out or cfg['name']}_eval.csv"
    if not a.summary_only:
        if not a.allow_unfinished:
            check_finished(specs(cfg, seeds))
        run(cfg, seeds, out, workers, a.limit)
    summary(cfg, out)


if __name__ == "__main__":
    main()
