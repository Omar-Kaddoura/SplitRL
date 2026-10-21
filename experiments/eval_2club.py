"""P3-M1: does the learned player beat greedy and 2CCEDVS on the 2-club game? [D58]

Test graphs: fresh sparse graphs (seeds 300+), sizes 20/40 (training sizes)
and 60/100 (bigger), five families (configs/rl_2club.json 'test'). Every
method starts from 2CCEDVS's solution. Per graph:
  twoclub      2CCEDVS's k (the published heuristic)
  start        the game's start (2CCEDVS without wasted isolated copies)
  equal steps (one game of 2n steps): greedy_h1, learned_h1 (best.pt)
  equal time 0.3 n s, repeated games from the best answer so far:
    greedy   10 different greedy players taking turns (D44)
    learned  the 10 snapshots taking turns (first 10 games plain, then 5% random)
The learned player runs on the CPU with one thread (D55). Rows appended per
graph (resumable): results/<name>_eval.csv; summary on stdout and
results/<name>_summary.csv. Run alone on the machine (wall-clock budgets).
Run: python3 -u -m experiments.eval_2club [--config configs/rl_2club.json] [--limit N] [--summary-only]
"""
import argparse
import csv
import json
import statistics as st
import time
import traceback
from datetime import datetime
from itertools import zip_longest

import networkx as nx
import torch

from experiments.common import ROOT, append_row, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from experiments.eval_pace import paired
from src.generators import from_config
from src.heuristics.twoclub import two_club_cevs
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps, play_time
from src.rl.twoclub import TwoClubProblem

KEYS = ["family", "n", "seed"]
P = TwoClubProblem()


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def test_graphs(t):
    groups = []
    for fam, spec in t["families"].items():
        fams = {"families": {fam: dict(spec)}}
        for n in t["sizes"]:
            groups.append([(fam, n, s, lambda f=fam, n=n, s=s, fams=fams: from_config(fams, f, n, s).graph)
                           for s in range(t["first_seed"], t["first_seed"] + t["seeds"])])
    return [x for tier in zip_longest(*groups) for x in tier if x is not None]


def evaluate_graph(G, best, snaps, t, ef):
    n = G.number_of_nodes()
    row = {"twoclub": two_club_cevs(G).k}
    start = P.start(G)
    row["start"] = P.full_cost(G, start)
    row["greedy_h1"] = play_steps(G, GreedyPolicy(seed=0), start, ef, seed=0, problem=P)[0]
    row["learned_h1"] = play_steps(G, LearnedPolicy(best), start, ef, problem=P)[0]
    makers = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i),
              "learned": lambda i: LearnedPolicy(snaps[i % len(snaps)], eps=0.0 if i < len(snaps) else 0.05)}
    for f in t["time_budget_per_node"]:
        tag = f"t{f:g}n"
        for name, make in makers.items():
            k, _, games, steps = play_time(G, make, start, f * n, ef, problem=P)
            row[f"{name}_{tag}"], row[f"{name}_{tag}_games"] = k, games
    row["best_known"] = min(v for c, v in row.items() if not c.endswith("_games"))
    return row


def gap(r, c):
    return 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)


def summary(out, t):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    tags = [f"t{f:g}n" for f in t["time_budget_per_node"]]
    cols = ["twoclub", "start", "greedy_h1", "learned_h1"] + [f"{m}_{g}" for g in tags for m in ("greedy", "learned")]
    groups = {"ALL": rows, "n=20-40 (training sizes)": [r for r in rows if int(r["n"]) <= 40],
              "n=60-100 (bigger)": [r for r in rows if int(r["n"]) > 40]}
    for fam in t["families"]:
        groups[fam] = [r for r in rows if r["family"] == fam]
    for fam in t["families"]:
        for n in t["sizes"]:
            groups[f"{fam} n={n}"] = [r for r in rows if r["family"] == fam and int(r["n"]) == n]
    groups = {g: R for g, R in groups.items() if R}
    out_rows = []
    print("\n% above the best answer on that graph (mean; lower is better); twoclub = 2CCEDVS")
    print(f"{'graphs':26s} {'#':>3s} " + " ".join(f"{c:>13s}" for c in cols))
    for g, R in groups.items():
        print(f"{g:26s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, c) for r in R):13.2f}" for c in cols))
        for c in cols:
            out_rows.append(dict(kind="gap", group=g, graphs=len(R), a=c, mean_gap=round(st.mean(gap(r, c) for r in R), 3)))
    pairs = [("learned_h1", "greedy_h1"), ("learned_h1", "twoclub")] + \
            [(f"learned_{g}", f"greedy_{g}") for g in tags] + [(f"greedy_h1", "twoclub")]
    print("\nHead-to-head: wins/ties/losses for the first (lower k wins), Wilcoxon p")
    print(f"{'graphs':26s} " + " ".join(f"{a + ' vs ' + b:>32s}" for a, b in pairs))
    for g, R in groups.items():
        cells = []
        for a, b in pairs:
            w, ti, l, p = paired([int(r[a]) for r in R], [int(r[b]) for r in R])
            cells.append(f"{w}/{ti}/{l} p={p:.2g}")
            out_rows.append(dict(kind="pair", group=g, graphs=len(R), a=a, b=b, wins=w, ties=ti, losses=l, p=f"{p:.3g}"))
        print(f"{g:26s} " + " ".join(f"{c:>32s}" for c in cells))
    for g in tags:
        print(f"Games at {g}: greedy {st.mean(float(r[f'greedy_{g}_games']) for r in rows):.1f}, "
              f"learned {st.mean(float(r[f'learned_{g}_games']) for r in rows):.1f}")
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    summ = out.with_name(out.name.replace("_eval.csv", "_summary.csv"))
    with open(summ, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"summary written to {summ.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_2club.json")
    p.add_argument("--name", help="trained run to evaluate (default from config)")
    p.add_argument("--out", help="output name (default <name>)")
    p.add_argument("--limit", type=int)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    t = cfg["test"]
    run = a.name or cfg["name"]
    out = ROOT / f"results/{a.out or run}_eval.csv"
    if not a.summary_only:
        torch.set_num_threads(1)
        best, snaps = load_agents([f"{a.config}:{run}"], "cpu", t["ensemble"])[run]
        done = load_done(out, KEYS)
        todo = [x for x in test_graphs(t) if (x[0], str(x[1]), str(x[2])) not in done]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{len(done)} graphs done, {len(todo)} to go")
        t0 = time.perf_counter()
        for i, (fam, n, seed, build) in enumerate(todo, 1):
            row = dict(family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                G = build()
                row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
                row.update(evaluate_graph(G, best, snaps, t, cfg["episode_factor"]))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            tag = f"t{t['time_budget_per_node'][-1]:g}n"
            msg = "ERROR " + row["error"][-200:] if row["error"] else (
                f"2CCEDVS {row['twoclub']} start {row['start']} | steps: greedy {row['greedy_h1']} learned "
                f"{row['learned_h1']} | {tag}: greedy {row['greedy_' + tag]} learned {row['learned_' + tag]}")
            log(f"{i}/{len(todo)} {fam} n={n} seed={seed}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    summary(out, t)


if __name__ == "__main__":
    main()
