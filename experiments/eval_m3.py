"""Checkpoint M3: generalisation and equal time [D50].

Trained agents only (no new training; both trained on 20-40 nodes):
A = Version A (m2), B = Version B trained 8 h (m2b_long). Test graphs, all
bigger than training or of unseen types: ER 50% / 30% with 60-100 nodes,
dense LFR and planted groups with 60/100 nodes, and the real PACE 2021
graphs with 41-100 nodes. Every method starts from GHCEVS's clusters.

  equal steps (one game of 2n steps): greedy_h1, A_h1, B_h1
  equal time, budgets of 0.1 n and 0.3 n seconds, repeated games from the best
  answer so far:
    greedy  10 different greedy players taking turns (D44)
    A, B    the 10 snapshots taking turns (first 10 games plain, then 5% random)
    ils     our iterated local search;  bestofn  best-of-N GHCEVS
Graphs are interleaved (seed by seed) so a partial run covers every group.
Rows appended per graph (resumable).
Run: python3 -u -m experiments.eval_m3 [--config configs/rl_m3.json] [--summary-only] [--limit N] [--out NAME]
"""
import argparse
import json
import statistics as st
import time
import traceback
from datetime import datetime
from itertools import zip_longest

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from src.exact.ilp import cevs_cost
from src.generators import from_config
from src.generators.pace import pace_instances
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps, play_time

KEYS = ["family", "n", "seed"]
TIMED = ["greedy", "A", "B", "ils", "bestofn"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def test_graphs(cfg):
    """(group, family, n, seed, build), interleaved over groups."""
    groups = []
    for fam, spec in cfg["families"].items():
        spec = dict(spec)
        sizes, k = spec.pop("sizes"), spec.pop("seeds")
        fams = {"families": {fam: spec}}
        for n in sizes:
            groups.append([(f"{fam} n={n}", fam, n, s,
                            lambda f=fam, n=n, s=s, fams=fams: from_config(fams, f, n, s).graph)
                           for s in range(cfg["first_seed"], cfg["first_seed"] + k)])
    pace = [inst for inst in pace_instances(max_n=cfg["pace"]["n_max"]) if inst.params["n"] >= cfg["pace"]["n_min"]]
    groups.append([("PACE n=" + ("41-70" if inst.params["n"] <= 70 else "71-100"), "pace:" + inst.name,
                    inst.params["n"], 0, lambda G=inst.graph: G) for inst in pace])
    return [x for tier in zip_longest(*groups) for x in tier if x is not None]


def evaluate_graph(G, agents, cfg):
    ef = cfg["episode_factor"]
    n = G.number_of_nodes()
    start = ghcevs(G).clusters
    row = {"ghcevs": cevs_cost(G, start)}
    row["greedy_h1"] = play_steps(G, GreedyPolicy(seed=0), start, ef, seed=0)[0]
    for name, (best, _) in agents.items():
        row[f"{name}_h1"] = play_steps(G, LearnedPolicy(best), start, ef)[0]
    makers = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i)}
    for name, (_, snaps) in agents.items():
        makers[name] = lambda i, s=snaps: LearnedPolicy(s[i % len(s)], eps=0.0 if i < len(s) else 0.05)
    for f in cfg["time_budget_per_node"]:
        b, tag = f * n, f"t{f:g}n"
        for name, make in makers.items():
            k, _, games, steps = play_time(G, make, start, b, ef)
            row[f"{name}_{tag}"], row[f"{name}_{tag}_games"] = k, games
        row[f"ils_{tag}"] = local_search(G, start, time_budget=b, seed=0).k
        row[f"bestofn_{tag}"] = best_of_n(G, n=10 ** 6, seed=0, time_budget=b)[0].k
    row["best_known"] = min(v for c, v in row.items() if not c.endswith("_games"))
    return row


def compare(R, a, b):
    x = np.array([int(r[a]) for r in R]); y = np.array([int(r[b]) for r in R])
    w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
    try:
        p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
    except ValueError:
        p = float("nan")
    return f"{w:3d}/{t:3d}/{l:3d} p={p:.2g}"


def group_of(r):
    if r["family"].startswith("pace:"):
        return "PACE n=" + ("41-70" if int(r["n"]) <= 70 else "71-100")
    return f"{r['family']} n={r['n']}"


def summary(out, cfg):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    tags = [f"t{f:g}n" for f in cfg["time_budget_per_node"]]
    cols = ["ghcevs", "greedy_h1", "A_h1", "B_h1"] + [f"{m}_{t}" for t in tags for m in TIMED]
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    groups = sorted({group_of(r) for r in rows})
    print("\n% above the best answer on that graph (mean; lower is better)")
    print(f"{'graphs':18s} {'#':>3s} " + " ".join(f"{c:>11s}" for c in cols))
    for g in groups + ["ALL"]:
        R = rows if g == "ALL" else [r for r in rows if group_of(r) == g]
        print(f"{g:18s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, c) for r in R):11.2f}" for c in cols))
    pairs = [("A_h1", "greedy_h1"), ("B_h1", "greedy_h1")] + \
            [(f"{m}_{t}", f"{o}_{t}") for t in tags for m in ("A", "B") for o in ("greedy", "ils")]
    print("\nHead-to-head: wins/ties/losses for the first, Wilcoxon p   (t0.1n = 0.1 s per node, e.g. 10 s at 100 nodes)")
    print(f"{'graphs':18s} " + " ".join(f"{a + ' vs ' + b:>28s}" for a, b in pairs))
    for g in groups + ["ALL"]:
        R = rows if g == "ALL" else [r for r in rows if group_of(r) == g]
        print(f"{g:18s} " + " ".join(f"{compare(R, a, b):>28s}" for a, b in pairs))
    print("\nGames played in the time budget (mean):",
          ", ".join(f"{m}_{t} {st.mean(float(r[f'{m}_{t}_games']) for r in rows):.1f}"
                    for t in tags for m in ("greedy", "A", "B")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_m3.json")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    p.add_argument("--out", help="output name (default from config), e.g. m3_smoke")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    out = ROOT / f"results/{a.out or cfg['name']}_eval.csv"
    if not a.summary_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"device {device}")
        loaded = load_agents(list(cfg["agents"].values()), device, 10)
        agents = dict(zip(cfg["agents"], loaded.values()))
        done = load_done(out, KEYS)
        todo = [x for x in test_graphs(cfg) if (x[1], str(x[2]), str(x[3])) not in done]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{len(done)} graphs done, {len(todo)} to go (about {sum(2.3 * x[2] for x in todo) / 3600:.1f} h)")
        t0 = time.perf_counter()
        for i, (group, fam, n, seed, build) in enumerate(todo, 1):
            row = dict(family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                G = build()
                row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
                row.update(evaluate_graph(G, agents, cfg))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            tag = f"t{cfg['time_budget_per_node'][-1]:g}n"
            msg = "ERROR" if row["error"] else (
                f"best {row['best_known']} | equal steps: greedy {row['greedy_h1']} A {row['A_h1']} B {row['B_h1']} | "
                f"{tag}: greedy {row['greedy_' + tag]} A {row['A_' + tag]} B {row['B_' + tag]} ils {row['ils_' + tag]}")
            log(f"{i}/{len(todo)} {group} seed={seed}: {msg} [{row['t_total']}s; about {eta / 3600:.1f} h left]")
    summary(out, cfg)


if __name__ == "__main__":
    main()
