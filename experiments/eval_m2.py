"""Checkpoint M2 evaluation (go/no-go) [D42].

Test graphs (never used in training): dense ER 30% / 50% and planted groups
at 20, 30, 40 nodes (10 seeds each), plus unseen types: dense LFR (40 nodes)
and the real PACE 2021 graphs with 20-40 nodes. Every game starts from
GHCEVS's clusters.

Methods per graph
  equal steps (one game of 2n steps):  learned H=1 (best.pt), learned H=10
      (best of the 10 snapshots), greedy H=1, greedy H=10 (10 seeds), random H=10
  equal time (1 s and 5 s):  learned (repeated games), greedy (repeated games),
      our iterated local search, best-of-N GHCEVS
Reported: % above the best answer found by any method, wins/ties/losses,
and a Wilcoxon signed-rank test for the key pairs.

Rows are appended per graph (resumable). Run after experiments.train_rl:
  python3 -u -m experiments.eval_m2 [--config configs/rl_m2.json] [--summary-only]
"""
import argparse
import json
import math
import statistics as st
import time
import traceback
from datetime import datetime

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, load_done
from src.generators import from_config
from src.generators.pace import pace_instances
from src.heuristics.best_of_n import best_of_n
from src.heuristics.ghcevs import ghcevs
from src.heuristics.local_search import local_search
from src.rl.dqn import Agent, LearnedPolicy
from src.rl.policies import GreedyPolicy, RandomPolicy
from src.rl.runners import play_steps, play_time


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def test_instances(cfg):
    t = cfg["test"]
    fams = {"families": t["families"]}
    for fam in t["families"]:
        for n in t["sizes"]:
            for s in t["seeds"]:
                yield ("test", fam, n, s, lambda f=fam, n=n, s=s: from_config(fams, f, n, s).graph)
    u = t["unseen"]
    if "lfr_dense" in u:
        spec = dict(u["lfr_dense"])
        sizes = spec.pop("sizes")
        lf = {"families": {"lfr_dense": spec}}
        for n in sizes:
            for s in t["seeds"]:
                yield ("unseen", "lfr_dense", n, s, lambda n=n, s=s: from_config(lf, "lfr_dense", n, s).graph)
    if "pace" in u:
        for inst in pace_instances(max_n=u["pace"]["n_max"]):
            if inst.params["n"] >= u["pace"]["n_min"]:
                yield ("unseen", "pace:" + inst.name, inst.params["n"], 0, lambda G=inst.graph: G)


def load_agent(path, device, cfg):
    ag = Agent(device=device, hidden=cfg["hidden"], rounds=cfg["rounds"], mode=cfg.get("action_mode", "vertex"))
    ag.online.load_state_dict(torch.load(path, map_location=device))
    ag.online.eval()
    return ag


METHODS = ["ghcevs", "learned_h1", "learned_h10", "greedy_h1", "greedy_h10", "random_h10"]


def evaluate_graph(G, best_agent, snap_agents, cfg):
    t = cfg["test"]
    ef = cfg["episode_factor"]
    gh = ghcevs(G)
    start = gh.clusters
    row = {"ghcevs": gh.k}
    row["learned_h1"] = play_steps(G, LearnedPolicy(best_agent), start, ef)[0]
    row["learned_h10"] = min(play_steps(G, LearnedPolicy(a), start, ef)[0] for a in snap_agents)
    row["greedy_h1"] = play_steps(G, GreedyPolicy(seed=0), start, ef, seed=0)[0]
    row["greedy_h10"] = min(play_steps(G, GreedyPolicy(seed=s), start, ef, seed=s)[0] for s in range(t["ensemble"]))
    row["random_h10"] = min(play_steps(G, RandomPolicy(seed=s), start, ef, seed=s)[0] for s in range(t["ensemble"]))
    for b in t["time_budgets"]:
        k, _, games, steps = play_time(G, lambda i: LearnedPolicy(best_agent, eps=0.0 if i == 0 else 0.05),
                                       start, b, ef)
        row[f"learned_t{b}"], row[f"learned_t{b}_steps"] = k, steps
        k, _, games, steps = play_time(G, lambda i: GreedyPolicy(seed=i), start, b, ef)
        row[f"greedy_t{b}"], row[f"greedy_t{b}_steps"] = k, steps
        row[f"ils_t{b}"] = local_search(G, start, time_budget=b, seed=0).k
        row[f"bestofn_t{b}"] = best_of_n(G, n=10 ** 6, seed=0, time_budget=b)[0].k
    keys = [k for k in row if not k.endswith("_steps")]
    row["best_known"] = min(row[k] for k in keys)
    return row


def summary(out, cfg):
    rows = [r for r in load_done(out, ["source", "family", "n", "seed"]).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    b = cfg["test"]["time_budgets"]
    cols = ["ghcevs", "random_h10", "greedy_h1", "learned_h1", "greedy_h10", "learned_h10"] + \
           [f"{m}_t{x}" for x in b for m in ("greedy", "learned", "ils", "bestofn")]
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    group = lambda r: r["family"] if r["source"] == "test" else ("PACE (unseen)" if r["family"].startswith("pace:") else r["family"] + " (unseen)")
    print("\n% above the best answer found by any method (mean over graphs; lower is better)")
    print(f"{'group':20s} {'#':>3s} " + " ".join(f"{c:>11s}" for c in cols))
    for gname in sorted({group(r) for r in rows}):
        R = [r for r in rows if group(r) == gname]
        print(f"{gname:20s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, c) for r in R):11.2f}" for c in cols))
    R = rows
    print(f"{'ALL':20s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, c) for r in R):11.2f}" for c in cols))

    print("\nHead-to-head (lower k is better): wins / ties / losses for the first method, Wilcoxon p-value")
    pairs = [("learned_h1", "greedy_h1"), ("learned_h10", "greedy_h10"),
             *[(f"learned_t{x}", f"greedy_t{x}") for x in b], *[(f"learned_t{x}", f"ils_t{x}") for x in b]]
    for a_, b_ in pairs:
        x = np.array([int(r[a_]) for r in R]); y = np.array([int(r[b_]) for r in R])
        w, t_, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
        try:
            pval = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
        except ValueError:
            pval = float("nan")
        print(f"  {a_:12s} vs {b_:12s}: {w:3d} / {t_:3d} / {l:3d}   p = {pval:.3g}")
    steps = [(f"learned_t{x}_steps", f"greedy_t{x}_steps") for x in b]
    for a_, b_ in steps:
        if a_ in R[0]:
            print(f"  steps played in the time budget: {a_} {st.mean(float(r[a_]) for r in R):.0f}, "
                  f"{b_} {st.mean(float(r[b_]) for r in R):.0f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_m2.json")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--name", help="run name (default from config), e.g. m2_smoke")
    p.add_argument("--limit", type=int, help="only the first N test graphs (smoke test)")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    if a.name:
        cfg["name"] = a.name
    name = cfg["name"]
    out = ROOT / f"results/{name}_eval.csv"
    if not a.summary_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckdir = ROOT / "checkpoints" / name
        snaps = sorted(ckdir.glob("snap_*.pt"))[-cfg["test"]["ensemble"]:]
        if not (ckdir / "best.pt").exists() or not snaps:
            raise SystemExit(f"no trained agent in {ckdir}; run experiments.train_rl first")
        best_agent = load_agent(ckdir / "best.pt", device, cfg)
        snap_agents = [load_agent(f, device, cfg) for f in snaps]
        log(f"device {device}; best.pt + {len(snap_agents)} snapshots")
        done = load_done(out, ["source", "family", "n", "seed"])
        todo = [x for x in test_instances(cfg) if (x[0], x[1], str(x[2]), str(x[3])) not in done]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{len(done)} graphs already done; {len(todo)} to evaluate")
        t0 = time.perf_counter()
        for i, (src, fam, n, seed, build) in enumerate(todo, 1):
            row = dict(source=src, family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                G = build()
                row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
                row.update(evaluate_graph(G, best_agent, snap_agents, cfg))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            el = time.perf_counter() - t0
            eta = el / i * (len(todo) - i)
            msg = "ERROR" if row["error"] else (f"best {row['best_known']}: learned {row['learned_h1']}/{row['learned_h10']} "
                                                f"greedy {row['greedy_h1']}/{row['greedy_h10']} | 5s: learned {row.get('learned_t5')} "
                                                f"ils {row.get('ils_t5')}")
            log(f"{i}/{len(todo)} {fam} n={n} seed={seed}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    summary(out, cfg)


if __name__ == "__main__":
    main()
