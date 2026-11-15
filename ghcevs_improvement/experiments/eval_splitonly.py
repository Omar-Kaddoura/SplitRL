"""P3s-M1: does the learned player beat greedy on the split-only game? [D60]

Split-only clustering = Cluster Vertex Splitting (Firbas et al. 2024),
inclusive splits, k = #splits. Test graphs: fresh graphs (seeds 300+), sizes
20/40 (training sizes) and 60/100 (bigger), five families
(configs/rl_splitonly.json 'test'). Every game starts from the greedy clique
cover. Per graph:
  cover        greedy clique cover (the start; no published heuristic exists)
  exact        optimum by the clique ILP (n <= exact_n_max, time limit; empty if not solved)
  equal steps (one game of 2n steps): greedy_h1, learned_h1 (best.pt)
  equal time 0.3 n s: greedy team (10 different players, D44), learned team
  (10 snapshots), bestofn (randomised greedy covers)
The learned player runs on the CPU with one thread (D55). Reference
best_known = the optimum if solved, else the best answer of any method.
Rows appended per graph (resumable): results/<name>_eval.csv; summary on
stdout and results/<name>_summary.csv. Run alone (wall-clock budgets).
Run: python3 -u -m experiments.eval_splitonly [--config configs/rl_splitonly.json] [--limit N] [--summary-only]
"""
import argparse
import csv
import json
import statistics as st
import time
import traceback
from datetime import datetime

import networkx as nx
import torch

from experiments.common import ROOT, append_row, load_done
from experiments.eval_2club import test_graphs
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from experiments.eval_pace import paired
from src.cluster_vertex_splitting import exact
from src.heuristics.clique_cover import best_of_n, cover_cost
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_steps, play_time
from src.rl.splitonly import SplitOnlyProblem

KEYS = ["family", "n", "seed"]
P = SplitOnlyProblem()
METHODS = ["cover", "greedy_h1", "learned_h1"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def evaluate_graph(G, best, snaps, t, ef):
    n = G.number_of_nodes()
    start = P.start(G)
    row = {"cover": cover_cost(G, start)}
    opt = exact(G, t["exact_time_limit"]) if n <= t["exact_n_max"] else None
    row["exact"] = "" if opt is None else opt
    row["greedy_h1"] = play_steps(G, GreedyPolicy(seed=0), start, ef, seed=0, problem=P)[0]
    row["learned_h1"] = play_steps(G, LearnedPolicy(best), start, ef, problem=P)[0]
    makers = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i),
              "learned": lambda i: LearnedPolicy(snaps[i % len(snaps)], eps=0.0 if i < len(snaps) else 0.05)}
    for f in t["time_budget_per_node"]:
        tag = f"t{f:g}n"
        for name, make in makers.items():
            k, _, games, steps = play_time(G, make, start, f * n, ef, problem=P)
            row[f"{name}_{tag}"], row[f"{name}_{tag}_games"] = k, games
        row[f"bestofn_{tag}"] = best_of_n(G, f * n, seed=0)[0]
    found = [v for c, v in row.items() if c != "exact" and not c.endswith("_games")]
    if opt is not None:
        assert opt <= min(found), f"a method beat the optimum ({min(found)} < {opt})"
    row["best_known"] = opt if opt is not None else min(found)
    return row


def gap(r, c):
    return 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)


def summary(out, t):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    tags = [f"t{f:g}n" for f in t["time_budget_per_node"]]
    cols = METHODS + [f"{m}_{g}" for g in tags for m in ("greedy", "learned", "bestofn")]
    groups = {"ALL": rows, "n=20-40 (training sizes)": [r for r in rows if int(r["n"]) <= 40],
              "n=60-100 (bigger)": [r for r in rows if int(r["n"]) > 40],
              "optimum known": [r for r in rows if r["exact"] != ""]}
    for fam in t["families"]:
        groups[fam] = [r for r in rows if r["family"] == fam]
    for fam in t["families"]:
        for n in t["sizes"]:
            groups[f"{fam} n={n}"] = [r for r in rows if r["family"] == fam and int(r["n"]) == n]
    groups = {g: R for g, R in groups.items() if R}
    out_rows = []
    print("\n% above the reference (the optimum where known, else the best answer found; mean; lower is better)")
    print(f"{'graphs':26s} {'#':>3s} " + " ".join(f"{c:>15s}" for c in cols) + "  optimal(greedy_h1/learned_h1)")
    for g, R in groups.items():
        opt = [r for r in R if r["exact"] != ""]
        hit = (f"{sum(int(r['greedy_h1']) == int(r['exact']) for r in opt)}/"
               f"{sum(int(r['learned_h1']) == int(r['exact']) for r in opt)} of {len(opt)}") if opt else ""
        print(f"{g:26s} {len(R):3d} " + " ".join(f"{st.mean(gap(r, c) for r in R):15.2f}" for c in cols) + f"  {hit}")
        for c in cols:
            out_rows.append(dict(kind="gap", group=g, graphs=len(R), a=c, mean_gap=round(st.mean(gap(r, c) for r in R), 3)))
    pairs = [("learned_h1", "greedy_h1"), ("learned_h1", "cover")] + \
            [(f"learned_{g}", f"greedy_{g}") for g in tags] + [(f"learned_{g}", f"bestofn_{g}") for g in tags]
    print("\nHead-to-head: wins/ties/losses for the first (lower k wins), Wilcoxon p")
    print(f"{'graphs':26s} " + " ".join(f"{a + ' vs ' + b:>34s}" for a, b in pairs))
    for g, R in groups.items():
        cells = []
        for a, b in pairs:
            w, ti, l, p = paired([int(r[a]) for r in R], [int(r[b]) for r in R])
            cells.append(f"{w}/{ti}/{l} p={p:.2g}")
            out_rows.append(dict(kind="pair", group=g, graphs=len(R), a=a, b=b, wins=w, ties=ti, losses=l, p=f"{p:.3g}"))
        print(f"{g:26s} " + " ".join(f"{c:>34s}" for c in cells))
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
    p.add_argument("--config", default="configs/rl_splitonly.json")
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
                f"cover {row['cover']} exact {row['exact'] or '-'} | steps: greedy {row['greedy_h1']} learned "
                f"{row['learned_h1']} | {tag}: greedy {row['greedy_' + tag]} learned {row['learned_' + tag]} "
                f"bestofn {row['bestofn_' + tag]}")
            log(f"{i}/{len(todo)} {fam} n={n} seed={seed}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    summary(out, t)


if __name__ == "__main__":
    main()
