"""Does the RL advantage grow on bigger dense graphs? [D48]

M2/M2b showed the learned player beats greedy only where greedy is weakest
(ER 50%). Here the trained agents (no new training) play ER 50% and 30%
graphs with 60, 80, 100 nodes (training used 20-40). One game of 2n steps
from GHCEVS per player, equal steps for everyone:
  greedy_h1, greedy_h10 (10 seeds), greedy_div10 (10 different greedy players, D44),
  <agent>_h1 (best.pt), <agent>_h10 (10 snapshots) for each agent.
Rows appended per graph (resumable); ER 50% first.
Run: python3 -u -m experiments.eval_large [--config configs/rl_large.json]
         [--agents configs/rl_m2.json configs/rl_m2b.json:m2b_long] [--out large] [--summary-only]
"""
import argparse
import json
import statistics as st
import time
import traceback
from datetime import datetime

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_m2 import load_agent
from src.generators import from_config
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps

KEYS = ["family", "n", "seed"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_agents(specs, device, ensemble):
    """specs: 'configs/x.json' or 'configs/x.json:run_name'. Returns {name: (best, snapshots)}."""
    out = {}
    for spec in specs:
        path, _, name = spec.partition(":")
        cfg = json.loads((ROOT / path).read_text())
        name = name or cfg["name"]
        ckdir = ROOT / "checkpoints" / name
        snaps = sorted(ckdir.glob("snap_*.pt"))[-ensemble:]
        if not (ckdir / "best.pt").exists() or len(snaps) < 2:
            raise SystemExit(f"no trained agent in {ckdir}")
        out[name] = (load_agent(ckdir / "best.pt", device, cfg), [load_agent(f, device, cfg) for f in snaps])
        log(f"agent {name}: mode {out[name][0].mode}, {len(snaps)} snapshots")
    return out


def evaluate_graph(G, agents, ef):
    gh = ghcevs(G)
    start = gh.clusters
    run = lambda pol, seed=0: play_steps(G, pol, start, ef, seed=seed)[0]
    t = time.perf_counter()
    greedy = [run(GreedyPolicy(seed=s), seed=s) for s in range(10)]
    row = {"ghcevs": gh.k, "greedy_h1": greedy[0], "greedy_h10": min(greedy),
           "sec_per_game_greedy": round((time.perf_counter() - t) / 10, 2)}
    row["greedy_div10"] = min(run(GreedyPolicy(tabu=tb, eps=e, seed=i), seed=i)
                              for i, (tb, e) in enumerate(GREEDY_VARIANTS))
    for name, (best, snaps) in agents.items():
        t = time.perf_counter()
        row[f"{name}_h1"] = run(LearnedPolicy(best))
        row[f"sec_per_game_{name}"] = round(time.perf_counter() - t, 2)
        row[f"{name}_h10"] = min(run(LearnedPolicy(a)) for a in snaps)
    row["best_known"] = min(v for k, v in row.items() if not k.startswith("sec_"))
    return row


def compare(rows, a, b):
    x = np.array([int(r[a]) for r in rows]); y = np.array([int(r[b]) for r in rows])
    w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
    try:
        p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
    except ValueError:
        p = float("nan")
    return f"{w:2d}/{t:2d}/{l:2d} p={p:.2g}"


def summary(out):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    agents = [k[:-3] for k in rows[0] if k.endswith("_h1") and k != "greedy_h1"]
    cols = ["greedy_h1", "greedy_h10", "greedy_div10"] + [f"{a}_h{h}" for a in agents for h in (1, 10)]
    gap = lambda r, c: 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)
    groups = sorted({(r["family"], int(r["n"])) for r in rows})
    print("\n% above the best answer on that graph (mean; lower is better)")
    print(f"{'graphs':12s} {'#':>2s} " + " ".join(f"{c:>13s}" for c in cols))
    for fam, n in groups:
        R = [r for r in rows if r["family"] == fam and int(r["n"]) == n]
        print(f"{fam + ' n=' + str(n):12s} {len(R):2d} " + " ".join(f"{st.mean(gap(r, c) for r in R):13.2f}" for c in cols))
    print("\nLearned vs greedy at equal steps: wins/ties/losses, Wilcoxon p")
    pairs = [(f"{a}_h1", "greedy_h1") for a in agents] + [(f"{a}_h10", "greedy_div10") for a in agents]
    print(f"{'graphs':12s} " + " ".join(f"{a + ' vs ' + b:>30s}" for a, b in pairs))
    for fam, n in groups + [("ALL", 0)]:
        R = rows if fam == "ALL" else [r for r in rows if r["family"] == fam and int(r["n"]) == n]
        label = "ALL" if fam == "ALL" else f"{fam} n={n}"
        print(f"{label:12s} " + " ".join(f"{compare(R, a, b):>30s}" for a, b in pairs))
    print("\nSeconds per game (2n steps):", ", ".join(
        f"{c[len('sec_per_game_'):]} {st.mean(float(r[c]) for r in rows):.1f}" for c in rows[0] if c.startswith("sec_per_game_")))
    print("Reading: if learned wins more often as n grows, RL helps most where greedy is weakest.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_large.json")
    p.add_argument("--agents", nargs="+", help="override the config's agents; 'config.json:run_name' allowed")
    p.add_argument("--out", help="output name (default from config)")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    out = ROOT / f"results/{a.out or cfg['name']}_eval.csv"
    if not a.summary_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"device {device}")
        agents = load_agents(a.agents or cfg["agents"], device, cfg["ensemble"])
        fams = {"families": {f: {k: v for k, v in spec.items() if k != "sizes"} for f, spec in cfg["families"].items()}}
        done = load_done(out, KEYS)
        todo = [(f, n, s) for f, spec in cfg["families"].items() for n in spec.get("sizes", cfg["sizes"])
                for s in cfg["seeds"] if (f, str(n), str(s)) not in done]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{len(done)} graphs done, {len(todo)} to go")
        t0 = time.perf_counter()
        for i, (fam, n, seed) in enumerate(todo, 1):
            row = dict(family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                G = from_config(fams, fam, n, seed).graph
                row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
                row.update(evaluate_graph(G, agents, cfg["episode_factor"]))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            msg = "ERROR" if row["error"] else f"best {row['best_known']} greedy {row['greedy_h1']}/{row['greedy_h10']} " + \
                " ".join(f"{nm} {row[nm + '_h1']}/{row[nm + '_h10']}" for nm in agents)
            log(f"{i}/{len(todo)} {fam} n={n} seed={seed}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    summary(out)


if __name__ == "__main__":
    main()
