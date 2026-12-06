"""N24 final test on the held-out real graphs: the TEST half of the PACE graphs
with 20-120 vertices (28) + the 4 social networks (32 graphs, as N23). Never used
for training or for choosing anything.

Players per graph (CEVS; every game is a separate job on one CPU core, big graphs
first, so the times per graph are exact and comparable):
  ILP              the N22 run (results/real_n21_cevs.csv, 60 s per graph): proven optimum or incumbent
  GHCEVS           the published heuristic
  greedy           the in-game greedy (most conflicts removed, first on ties); greedy_best5 = best of it and 4
                   runs with random ties (it can chain additions until the budget rule on dense graphs: slow)
  base             the greedy with an add penalty (BiasedGreedyPolicy(bias), bias tuned on the train half; the
                   base player of the rollout labels); base_best5 / base_best10 = with 4 / 9 random-tie runs;
                   base_sametime = random-tie runs until the time of learned_best10 is used (at least 10 runs)
  n21_best5        SplitRL of N22 (N21 network, full move list; from results/real_n21_cevs.csv)
  learned          N24 network on the short move list (api.act: score Q * m in operations, leaves the base move
                   only for a predicted gain above delta; delta from best.json): one run
  learned_best5 / learned_best10  best of that run and 4 / 9 runs sampling ~ exp(score / temp), temp in operations
Every learned episode is checked by verify_episode (an invalid one never counts).
Reference: the proven optimum, else the best cost known among all players and the ILP incumbent.
Outputs: results/n24_test.csv (per graph), results/n24.md (tables).
Run: python3 -u -m experiments.n24_eval --ckpt checkpoints/n24_api/best.pt [--workers 13 --temp 1.0]
     python3 -m experiments.n24_eval --summary
"""
import argparse
import csv
import json
import multiprocessing
import statistics as st
import time
from pathlib import Path

import numpy as np

from experiments import ROOT, append_row, log
from experiments.real_eval import real_graphs
from experiments.train import gap, sign_test

_AGENT = None
TITLE = "N24: SplitRL (rollout-trained network) on held-out real graphs"
OUT = ROOT / "results" / "n24_test.csv"
MD = ROOT / "results" / "n24.md"


def init(ckpt, hidden, rounds):
    global _AGENT
    import torch
    from direct_conflict_rl.dqn import Agent
    from experiments.train import load_weights
    torch.set_num_threads(1)
    _AGENT = Agent("cpu", hidden, rounds, seed=0)
    load_weights(_AGENT, ckpt, "cpu")
    _AGENT.online.eval()


def run_one(args):
    """One game (or one GHCEVS run) on one core: (kind, graph index, run index, cost or None, seconds).
    greedy / base run 0 = deterministic, run r >= 1 = random ties with seed r - 1;
    learned run 0 = best score, run r >= 1 = sampling with seed 1000 * graph + r."""
    kind, gi, G, r, temp, delta, bias = args
    from direct_conflict_rl.policies import BiasedGreedyPolicy, run_episode
    from direct_conflict_rl.problems import baseline, make_game
    from direct_conflict_rl.verify import verify_episode
    t = time.perf_counter()
    if kind == "ghcevs":
        k = baseline("cevs", G)
    elif kind in ("greedy", "base"):
        e = make_game("cevs", G)
        run_episode(e, BiasedGreedyPolicy((0, 0, 0) if kind == "greedy" else bias, seed=None if r == 0 else r - 1))
        k = e.k
    else:
        from direct_conflict_rl.api import play
        _AGENT.rng = np.random.default_rng(1000 * gi + r)
        e = play(_AGENT, [make_game("cevs_top", G)], [0.0 if r == 0 else temp], delta, bias)[0]
        try:
            verify_episode(G, e)
            k = e.k
        except AssertionError:
            k = None
    return kind, gi, r, k, time.perf_counter() - t


def collect(pool, jobs, res):
    for kind, gi, r, k, sec in pool.imap_unordered(run_one, jobs):
        res[kind, gi, r] = (k, sec)


def build_row(name, fam, G, gi, res, K, n_same, KG):
    row = {"graph": name, "family": fam, "n": G.number_of_nodes(), "m": G.number_of_edges()}
    row["ghcevs"], s = res.get(("ghcevs", gi, 0), ("", ""))
    row["ghcevs_s"] = "" if s == "" else round(s, 3)
    g = [res["greedy", gi, r] for r in range(KG) if ("greedy", gi, r) in res]
    b = [res["base", gi, r] for r in range(n_same)]
    lr = [res["learned", gi, r] for r in range(K)]
    if g:      # N25: the slow in-game greedy can be played in a later run (--only greedy)
        row["greedy"], row["greedy_s"] = g[0][0], round(g[0][1], 3)
        row["greedy_best5"] = min(k for k, _ in g[:5])
        row["greedy_best10"] = min(k for k, _ in g[:10])
    else:
        row["greedy"] = row["greedy_s"] = row["greedy_best5"] = row["greedy_best10"] = ""
    row["base"], row["base_s"] = b[0][0], round(b[0][1], 3)
    row["base_best5"], row["base_best10"] = min(k for k, _ in b[:5]), min(k for k, _ in b[:K])
    row["base_best10_s"] = round(sum(s for _, s in b[:K]), 3)
    row["base_sametime"], row["base_sametime_runs"] = min(k for k, _ in b), n_same
    row["mix_best10"] = min(row["greedy_best5"], row["base_best5"]) if g else ""   # 5 greedy + 5 base runs
    valid = [k for k, _ in lr if k is not None]
    row["invalid"] = K - len(valid)
    row["learned"] = "" if lr[0][0] is None else lr[0][0]
    row["learned_s"] = round(lr[0][1], 3)
    row["learned_best5"] = min((k for k, _ in lr[:5] if k is not None), default="")
    row["learned_best10"] = min(valid, default="")
    row["learned_best10_s"] = round(sum(s for _, s in lr), 3)
    return row


PLAYERS = ["ghcevs", "greedy", "greedy_best5", "greedy_best10", "n21_best5", "base", "base_best5", "base_best10",
           "base_sametime", "mix_best10", "learned", "learned_best5", "learned_best10"]


def references(rows):
    for r in rows:
        known = [int(r[p]) for p in PLAYERS if r.get(p, "") != ""]
        if r["exact"] != "":
            known.append(int(r["exact"]))
        r["ref"] = int(r["exact"]) if r["proven"] == 1 else min(known)


def summary():
    rows = list(csv.DictReader(open(OUT)))
    if not rows:
        return
    for r in rows:
        r["proven"] = int(r["proven"])
    L = [f"# {TITLE}", "",
         "CEVS on held-out real graphs, never used for training or for choosing anything (test set: the TEST half of "
         "the PACE 2021 graphs with 20-120 vertices + 4 social networks; training: crops of 21 train-half graphs; "
         "6 other train-half graphs chose the checkpoint and the margin). Every game ran on one CPU core.",
         "Gap = % above the proven optimum (ILP, 60 s), else above the best cost known among all players. "
         "W/T/L = per graph, lower cost wins; p = two-sided sign test. Base = the in-game greedy with an add penalty "
         "(tuned on the train half), the player SplitRL N24 learned to improve.", ""]
    names = {"ghcevs": "GHCEVS (published)", "greedy": "in-game greedy", "greedy_best5": "greedy best of 5", "greedy_best10": "greedy best of 10",
             "mix_best10": "greedy best of 5 + base best of 5",
             "n21_best5": "SplitRL N21 best of 5 (N22)", "base": "base greedy", "base_best5": "base best of 5",
             "base_best10": "base best of 10", "base_sametime": "base, same time as SplitRL best of 10",
             "learned": "**SplitRL N24 one run**", "learned_best5": "**SplitRL N24 best of 5**",
             "learned_best10": "**SplitRL N24 best of 10**"}

    def num(r, k):
        return None if r.get(k, "") in ("", None) else int(r[k])

    def gapcol(g, k):
        v = [gap(num(r, k), int(r["ref"])) for r in g if num(r, k) is not None]
        return f"{st.mean(v):.2f}%" if v else "-"

    def wtl(g, a, b):
        pairs = [(num(r, a), num(r, b)) for r in g if num(r, a) is not None and num(r, b) is not None]
        w = sum(x < y for x, y in pairs)
        lo = sum(x > y for x, y in pairs)
        return f"{w}/{len(pairs) - w - lo}/{lo} (p={sign_test(w, lo):.2g})"

    groups = [("all", rows)] + [(f, [r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})]
    groups += [(f"{lo}-{hi} vertices", [r for r in rows if lo <= int(r["n"]) <= hi]) for lo, hi in ((15, 40), (41, 80), (81, 120))]
    L += ["## Gap to the reference (mean over graphs)", "",
          "| graphs | count | proven | " + " | ".join(names[p] for p in PLAYERS) + " |",
          "|" + "---|" * (3 + len(PLAYERS))]
    for gname, g in groups:
        if g:
            L.append(f"| {gname} | {len(g)} | {sum(r['proven'] for r in g)} | " + " | ".join(gapcol(g, p) for p in PLAYERS) + " |")
    L += ["", "## Total cost over the graphs (sum of operations)", "",
          "| graphs | " + " | ".join(names[p] for p in PLAYERS) + " |", "|" + "---|" * (1 + len(PLAYERS))]
    for gname, g in groups:
        if g:
            L.append(f"| {gname} | " + " | ".join(str(sum(num(r, p) for r in g)) if all(num(r, p) is not None for r in g)
                                                  else "-" for p in PLAYERS) + " |")
    L += ["", "## Per graph wins / ties / losses (SplitRL N24 first)", "",
          "| graphs | best10 vs base best10 | best10 vs base same time | best10 vs greedy best10 | best10 vs greedy+base 5+5 "
          "| best10 vs GHCEVS | best10 vs N21 best5 | one run vs base | one run vs greedy | one run vs GHCEVS |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for gname, g in groups:
        if g:
            L.append(f"| {gname} | {wtl(g, 'learned_best10', 'base_best10')} | {wtl(g, 'learned_best10', 'base_sametime')} "
                     f"| {wtl(g, 'learned_best10', 'greedy_best10')} | {wtl(g, 'learned_best10', 'mix_best10')} "
                     f"| {wtl(g, 'learned_best10', 'ghcevs')} "
                     f"| {wtl(g, 'learned_best10', 'n21_best5')} | {wtl(g, 'learned', 'base')} "
                     f"| {wtl(g, 'learned', 'greedy')} | {wtl(g, 'learned', 'ghcevs')} |")
    sec = lambda k: st.mean([float(r[k]) for r in rows if r.get(k, "") != ""] or [float("nan")])
    L += ["", "## Time per graph (one CPU core)", "",
          f"GHCEVS {sec('ghcevs_s'):.2f} s, in-game greedy {sec('greedy_s'):.2f} s, base {sec('base_s'):.2f} s, "
          f"base best of 10 {sec('base_best10_s'):.2f} s, SplitRL N24 one run {sec('learned_s'):.2f} s, "
          f"best of 10 {sec('learned_best10_s'):.2f} s; base same time: "
          f"{st.mean(int(r['base_sametime_runs']) for r in rows):.0f} runs per graph on average. "
          f"Invalid SplitRL episodes: {sum(int(r['invalid']) for r in rows)}.", "",
          "## Per graph (cost = number of operations; * = proven optimum)", "",
          "| graph | n | m | ILP | GHCEVS | greedy | greedy best10 | base | base best10 | base same time | N21 best5 "
          "| SplitRL one run | SplitRL best10 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ex = f"{r['exact']}{'*' if r['proven'] == 1 else ''}" if r["exact"] != "" else "-"
        L.append(f"| {r['graph']} ({r['family']}) | {r['n']} | {r['m']} | {ex} | {r['ghcevs']} | {r['greedy']} "
                 f"| {r['greedy_best10']} | {r['base']} | {r['base_best10']} | {r['base_sametime']} | {r['n21_best5']} "
                 f"| {r['learned']} | {r['learned_best10']} |")
    text = "\n".join(L) + "\n"
    MD.write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "n24_api" / "best.pt"))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--temp", type=float, default=1.0, help="sampling temperature, in operations")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--K-greedy", type=int, default=10, help="runs of the in-game greedy (best of)")
    ap.add_argument("--title", default="N24: SplitRL (rollout-trained network) on held-out real graphs")
    ap.add_argument("--max-same", type=int, default=200, help="cap on the base runs of the same-time player")
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--set", default="test", choices=("test", "val", "dense"),
                    help="val: the 6 validation graphs of the train half; dense: the 5 big dense graphs of N25")
    ap.add_argument("--only", default="all", choices=("all", "quick", "greedy"),
                    help="N25: quick = all players but the in-game greedy; greedy = only the in-game greedy, "
                         "merged with the games of an earlier quick run (results/n24_<tag>_games.csv)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--delta", type=float, default=None, help="deviation margin; default: best.json next to the checkpoint")
    ap.add_argument("--bias", type=float, nargs=3, default=None, help="base player; default: best.json")
    a = ap.parse_args()
    global OUT, MD, TITLE
    TITLE = a.title
    if a.set != "test" or a.tag:
        tag = a.tag or a.set
        OUT = ROOT / "results" / f"n24_{tag}.csv"
        MD = ROOT / "results" / f"n24_{tag}.md"
    if a.summary:
        summary()
        return
    bj = Path(a.ckpt).parent / "best.json"
    info = json.loads(bj.read_text()) if bj.exists() else {}
    delta = a.delta if a.delta is not None else float(info.get("delta", 0.0))
    bias = tuple(a.bias) if a.bias is not None else tuple(info.get("bias", (0.0, 0.0, 0.0)))
    from direct_conflict_rl.problems import make_game
    if a.set == "val":
        from experiments.pace import n24_split
        graphs = [(nm, f, G) for nm, f, G in n24_split()[1] if not make_game("cevs", G).done]
    elif a.set == "dense":
        from experiments.pace import dense_graphs
        graphs = dense_graphs()
    else:
        graphs = [(nm, f, G) for nm, f, G in real_graphs(20, 120, "test") if not make_game("cevs", G).done]
    if a.limit:
        graphs = graphs[:a.limit]
    n22 = {r["graph"]: r for r in csv.DictReader(open(ROOT / "results" / "real_n21_cevs.csv"))}
    log(f"N24 {a.set}: {len(graphs)} real graphs, checkpoint {a.ckpt}, K={a.K}, temp={a.temp}, delta={delta}, bias={bias}")
    order = sorted(range(len(graphs)), key=lambda i: -graphs[i][2].number_of_edges())     # big ones first
    res = {}
    games = OUT.with_name(OUT.stem + "_games.csv")
    n_same = {}
    if a.only == "greedy":           # the other players come from the earlier quick run
        for r in csv.DictReader(open(games)):
            res[r["kind"], int(r["graph"]), int(r["run"])] = (None if r["cost"] == "" else int(r["cost"]), float(r["sec"]))
        n_same = {i: sum(1 for k in res if k[0] == "base" and k[1] == i) for i in order}
    quick = ("learned", "base", "ghcevs") if a.only != "greedy" else ()
    slow = ("greedy",) if a.only != "quick" else ()
    with multiprocessing.get_context("spawn").Pool(a.workers, initializer=init,
                                                   initargs=(a.ckpt, a.hidden, a.rounds)) as pool:
        per = []
        for i in order:
            G = graphs[i][2]
            per.append([(kind, i, G, r, a.temp, delta, bias) for r in range(a.K) for kind in ("learned", "base") if kind in quick]
                       + [("greedy", i, G, r, a.temp, delta, bias) for r in range(a.K_greedy) if slow]
                       + [("ghcevs", i, G, 0, a.temp, delta, bias)] * ("ghcevs" in quick))
        # interleave the graphs (big ones first in each round): no burst of slow, memory-hungry greedy games
        jobs = [p[j] for j in range(max(map(len, per))) for p in per if j < len(p)]
        t0 = time.perf_counter()
        collect(pool, jobs, res)
        log(f"phase 1 done ({len(jobs)} games, {(time.perf_counter() - t0) / 60:.1f} min)")
        # phase 2: more random-tie base runs, until the time of the learned best of K is used
        jobs = []
        for i in order if quick else ():
            lt = sum(res["learned", i, r][1] for r in range(a.K))
            bt = st.mean(res["base", i, r][1] for r in range(a.K))
            n_same[i] = min(a.max_same, max(a.K, int(lt // max(bt, 1e-6))))
            jobs += [("base", i, graphs[i][2], r, a.temp, delta, bias) for r in range(a.K, n_same[i])]
        collect(pool, jobs, res)
        log(f"phase 2 done ({len(jobs)} more base games, {(time.perf_counter() - t0) / 60:.1f} min in all)")
    with open(games, "w", newline="") as f:      # every game, so a later --only greedy run can merge
        w = csv.writer(f)
        w.writerow(["kind", "graph", "run", "cost", "sec"])
        for (kind, gi, r), (k, sec) in sorted(res.items()):
            w.writerow([kind, gi, r, "" if k is None else k, round(sec, 3)])
    rows = []
    for i in order:
        name, fam, G = graphs[i]
        row = build_row(name, fam, G, i, res, a.K, n_same[i], a.K_greedy)
        p = n22.get(name, {})
        row["exact"], row["proven"] = p.get("exact", ""), int(p.get("proven", 0) or 0)
        row["n21_best5"] = p.get("splitrl_best", "")
        rows.append(row)
        log(f"{name} n={row['n']}: GHCEVS {row['ghcevs']} greedy {row['greedy']} (best5 {row['greedy_best5']}) | "
            f"base {row['base']} best10 {row['base_best10']} same-time {row['base_sametime']} ({n_same[i]} runs) | "
            f"N24 {row['learned']} best10 {row['learned_best10']} ({row['learned_best10_s']:.0f} s) | "
            f"ILP {row['exact']}{'*' if row['proven'] else ''}")
    references(rows)
    keyorder = {nm: i for i, (nm, _, _) in enumerate(graphs)}
    rows.sort(key=lambda r: keyorder[r["graph"]])
    OUT.unlink(missing_ok=True)
    for r in rows:
        append_row(OUT, r)
    summary()


if __name__ == "__main__":
    main()
