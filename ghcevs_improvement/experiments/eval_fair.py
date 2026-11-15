"""Fairness check for the M2 ensemble result [D44].

M2 found: best of the 10 learned snapshots beats best of 10 greedy runs
(p = 0.0003), but the 10 learned players are 10 different networks while the
10 greedy runs differ only in tie-breaking. Is the gain learning, or just
variety? Four teams of 10 players, one game of 2n steps each, from GHCEVS,
on the same 115 M2 test graphs:

  learned_h10    the 10 learned snapshots (as in M2)
  learned_eps10  one network (best.pt) played 10 times with 5% random moves
  greedy_h10     greedy, 10 tie-breaking seeds (as in M2)
  greedy_div10   10 DIFFERENT greedy players: tabu length and random-move rate vary

Key question: learned_h10 vs greedy_div10. Rows appended per graph (resumable).
Run: python3 -u -m experiments.eval_fair [--config configs/rl_m2.json] [--summary-only] [--limit N]
"""
import argparse
import json
import statistics as st
import time
import traceback
from datetime import datetime

import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, load_done
from experiments.eval_m2 import load_agent, test_instances
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps

# 10 varied greedy players: (tabu length, random-move rate)
GREEDY_VARIANTS = [(1, 0.0), (3, 0.0), (5, 0.0), (8, 0.0), (12, 0.0),
                   (3, 0.05), (5, 0.05), (8, 0.05), (5, 0.10), (8, 0.10)]
TEAMS = ["learned_h10", "learned_eps10", "greedy_h10", "greedy_div10"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def evaluate_graph(G, best_agent, snap_agents, ef):
    start = ghcevs(G).clusters
    run = lambda pol, seed=0: play_steps(G, pol, start, ef, seed=seed)[0]
    return {
        "learned_h10": min(run(LearnedPolicy(a)) for a in snap_agents),
        "learned_eps10": min(run(LearnedPolicy(best_agent, eps=0.05), seed=s) for s in range(10)),
        "greedy_h10": min(run(GreedyPolicy(seed=s), seed=s) for s in range(10)),
        "greedy_div10": min(run(GreedyPolicy(tabu=t, eps=e, seed=i), seed=i)
                            for i, (t, e) in enumerate(GREEDY_VARIANTS)),
    }


def summary(out):
    rows = [r for r in load_done(out, ["source", "family", "n", "seed"]).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    for r in rows:
        r["best"] = min(int(r[t]) for t in TEAMS)
    gap = lambda r, c: 100 * (int(r[c]) - r["best"]) / max(r["best"], 1)
    group = lambda r: r["family"] if r["source"] == "test" else ("PACE (unseen)" if r["family"].startswith("pace:") else r["family"] + " (unseen)")
    print("\n% above the best of the four teams (mean over graphs; lower is better)")
    print(f"{'group':20s} {'#':>3s} " + " ".join(f"{t:>14s}" for t in TEAMS))
    for gname in sorted({group(r) for r in rows}) + ["ALL"]:
        R = rows if gname == "ALL" else [r for r in rows if group(r) == gname]
        print(f"{gname:20s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, t) for r in R):14.2f}" for t in TEAMS))
    print("\nHead-to-head: wins / ties / losses for the first team, Wilcoxon p-value")
    for a, b in [("learned_h10", "greedy_div10"), ("learned_h10", "greedy_h10"),
                 ("learned_eps10", "greedy_div10"), ("greedy_div10", "greedy_h10"),
                 ("learned_h10", "learned_eps10")]:
        x = np.array([int(r[a]) for r in rows]); y = np.array([int(r[b]) for r in rows])
        w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
        try:
            p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
        except ValueError:
            p = float("nan")
        print(f"  {a:14s} vs {b:14s}: {w:3d} / {t:3d} / {l:3d}   p = {p:.3g}")
    print("\nReading: if learned_h10 still beats greedy_div10 clearly (small p, more wins than losses),"
          "\nthe M2 ensemble gain is learning; if not, it came from variety.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_m2.json")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    name = cfg["name"]
    out = ROOT / f"results/{name}_fair.csv"
    if not a.summary_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckdir = ROOT / "checkpoints" / name
        snaps = sorted(ckdir.glob("snap_*.pt"))[-cfg["test"]["ensemble"]:]
        if not (ckdir / "best.pt").exists() or len(snaps) < 2:
            raise SystemExit(f"no trained agent in {ckdir}")
        best_agent = load_agent(ckdir / "best.pt", device, cfg)
        snap_agents = [load_agent(f, device, cfg) for f in snaps]
        done = load_done(out, ["source", "family", "n", "seed"])
        todo = [x for x in test_instances(cfg) if (x[0], x[1], str(x[2]), str(x[3])) not in done]
        if a.limit:
            todo = todo[:a.limit]
        log(f"device {device}; {len(snap_agents)} snapshots; {len(done)} graphs done, {len(todo)} to go")
        t0 = time.perf_counter()
        for i, (src, fam, n, seed, build) in enumerate(todo, 1):
            row = dict(source=src, family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                row.update(evaluate_graph(build(), best_agent, snap_agents, cfg["episode_factor"]))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            msg = "ERROR" if row["error"] else " ".join(f"{t}={row[t]}" for t in TEAMS)
            log(f"{i}/{len(todo)} {fam} n={n} seed={seed}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    summary(out)


if __name__ == "__main__":
    main()
