"""N22: SplitRL on real-world graphs, as it is (trained only on synthetic graphs).

Graphs:
  PACE 2021 Cluster Editing exact-track instances with nmin <= n <= nmax (built
  from real data: action-sequence similarity graphs and the Jena set), fetched by
  ../ghcevs_improvement/scripts/get_pace2021.sh (not in git, licence);
  four classic social networks shipped with networkx: Zachary's karate club,
  Les Miserables, Florentine families, Davis southern women.
Per problem and graph: the exact method (ILP, time limit; none for 2-club), the
problem's published / standard heuristic, the in-game greedy, SplitRL (one
greedy run of the network) and SplitRL best of 1 + k sampled runs. Every
SplitRL episode is checked by verify.verify_episode.
Reference per graph: the proven optimum, else the best cost known.

Outputs: results/real_<tag>_<problem>.csv (one row per graph) and, with
--summary, results/real_<tag>.md.
Run: python3 -u -m experiments.real_eval --problem cevs --ckpt checkpoints/n20_cevs/best.pt --tag n20
     python3 -m experiments.real_eval --summary --tag n20
"""
import argparse
import csv
import multiprocessing
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import torch

from experiments import ROOT, append_row, log
from experiments.train import exact as exact_job, gap, load_weights, sign_test
from direct_conflict_rl.dqn import Agent, play_batch
from direct_conflict_rl.policies import GreedyPolicy, run_episode
from direct_conflict_rl.problems import BASELINE_NAME, baseline, make_game
from direct_conflict_rl.verify import verify_episode

PACE = ROOT.parent / "ghcevs_improvement" / "data" / "pace2021"
BF = {"cevs": 1.0, "splitonly": 2.0, "twoclub": 1.0}
SOCIAL = (("karate club", nx.karate_club_graph), ("Les Miserables", nx.les_miserables_graph),
          ("Florentine families", nx.florentine_families_graph),
          ("Davis southern women", nx.davis_southern_women_graph))


def load_gr(path):
    """PACE .gr: 'p cep n m', then 1-based edges."""
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t or t[0] == "c":
                continue
            if t[0] == "p":
                G.add_nodes_from(range(int(t[2])))
            else:
                G.add_edge(int(t[0]) - 1, int(t[1]) - 1)
    return G


def plain(G):
    """Unweighted, integer-labelled copy (drops weights and attributes)."""
    G = nx.convert_node_labels_to_integers(G)
    H = nx.Graph()
    H.add_nodes_from(range(G.number_of_nodes()))
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    return H


def real_graphs(nmin, nmax):
    out = []
    meta = list(csv.DictReader(open(PACE / "pace-exact.csv")))
    for r in meta:
        n = int(r["n"])
        if nmin <= n <= nmax:
            fam = r["original instance"].split("/")[2].replace("_converted", "").replace("_", "-")
            out.append((r["file"].replace(".gr", ""), f"PACE {fam}", load_gr(PACE / "exact" / r["file"])))
    for name, fn in SOCIAL:
        out.append((name, "social", plain(fn())))
    return out


def run_problem(args):
    problem = args.problem
    graphs = [(name, fam, G) for name, fam, G in real_graphs(args.nmin, args.nmax)
              if not make_game(problem, G, BF[problem]).done]
    if args.limit:
        graphs = graphs[:args.limit]
    log(f"{problem}: {len(graphs)} real graphs with something to fix")
    out = ROOT / "results" / f"real_{args.tag}_{problem}.csv"
    out.unlink(missing_ok=True)

    # exact method (in parallel processes)
    t0 = time.perf_counter()
    jobs = [(G, args.exact_seconds, args.max_candidates, problem) for _, _, G in graphs]
    if problem == "twoclub":
        ex_res = [(None, False, 0.0)] * len(graphs)
    elif args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            ex_res = list(ex.map(exact_job, jobs))
    else:
        ex_res = [exact_job(j) for j in jobs]
    log(f"exact method done ({time.perf_counter() - t0:.0f} s), proven {sum(r[1] for r in ex_res)}")

    rows = []
    for (name, fam, G), (k, proven, sec) in zip(graphs, ex_res):
        t = time.perf_counter()
        b = baseline(problem, G)
        bs = time.perf_counter() - t
        e = make_game(problem, G, BF[problem])
        run_episode(e, GreedyPolicy())
        rows.append({"graph": name, "family": fam, "n": G.number_of_nodes(), "m": G.number_of_edges(),
                     "exact": "" if k is None else k, "proven": int(proven), "exact_seconds": sec,
                     "baseline": b, "baseline_seconds": round(bs, 4), "greedy": e.k})
    log("baselines and greedy done")

    # SplitRL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = Agent(device, 64, 3, seed=0)
    if args.ckpt != "none":
        load_weights(agent, args.ckpt, device)
    agent.online.eval()

    def play_all(temp, seed):
        agent.rng = np.random.default_rng(seed)
        res, secs = [], []
        for i in range(0, len(graphs), args.chunk):
            part = graphs[i:i + args.chunk]
            t = time.perf_counter()
            envs = play_batch(agent, [make_game(problem, G, BF[problem]) for _, _, G in part], temp=temp)
            dt = (time.perf_counter() - t) / len(part)
            for (_, _, G), env in zip(part, envs):
                try:
                    verify_episode(G, env)
                    res.append(env.k)
                except AssertionError as err:          # never count an invalid solution
                    log(f"INVALID SplitRL episode on {part[0][0]}..: {err}")
                    res.append(None)
                secs.append(dt)
        return res, secs

    first, secs = play_all(0.0, 0)
    best = list(first)
    total = list(secs)
    for s in range(args.samples):
        more, msecs = play_all(args.temp, 1000 + s)
        best = [min(x for x in (a, b) if x is not None) if (a is not None or b is not None) else None
                for a, b in zip(best, more)]
        total = [x + y for x, y in zip(total, msecs)]
    for r, a, b, s1, s2 in zip(rows, first, best, secs, total):
        r.update(splitrl="" if a is None else a, splitrl_best="" if b is None else b,
                 splitrl_seconds=round(s1, 3), splitrl_best_seconds=round(s2, 3), samples=args.samples,
                 checkpoint=args.ckpt)
        known = [x for x in (r["baseline"], r["greedy"], a, b) if x not in (None, "")]
        if r["exact"] != "":
            known.append(r["exact"])
        r["ref"] = r["exact"] if r["proven"] else min(known)
        append_row(out, r)
    log(f"wrote {out}")


def summary(tag):
    lines = [f"# SplitRL on real-world graphs ({tag})", "",
             "SplitRL was trained only on synthetic graphs and is used here as it is (no training on these graphs).",
             "PACE = PACE 2021 Cluster Editing instances (built from real data); social = classic networks shipped with networkx.",
             "Gap = % above the proven optimum, else above the best cost known. W/T/L = per graph, lower cost wins; p = sign test.", ""]
    for problem in ("cevs", "twoclub", "splitonly"):
        path = ROOT / "results" / f"real_{tag}_{problem}.csv"
        if not path.exists():
            continue
        rows = [r for r in csv.DictReader(open(path)) if r["splitrl"] != ""]
        heur = BASELINE_NAME[problem]
        lines += [f"## {problem} (heuristic: {heur})", "",
                  "| graphs | count | exact solved | SplitRL | SplitRL best-k | heuristic | in-game greedy "
                  "| SplitRL vs heuristic | best-k vs heuristic | s/graph SplitRL / best-k / heuristic |",
                  "|" + "---|" * 10]
        groups = [("all", rows)] + [(f, [r for r in rows if r["family"] == f])
                                    for f in sorted({r["family"] for r in rows})]
        for name, g in groups:
            if not g:
                continue
            G = lambda k: st.mean(gap(int(r[k]), int(r["ref"])) for r in g)

            def wtl(k):
                w = sum(int(r[k]) < int(r["baseline"]) for r in g)
                l = sum(int(r[k]) > int(r["baseline"]) for r in g)
                return f"{w}/{len(g) - w - l}/{l} (p={sign_test(w, l):.3g})"
            lines.append(f"| {name} | {len(g)} | {sum(int(r['proven']) for r in g)} | {G('splitrl'):.2f}% "
                         f"| **{G('splitrl_best'):.2f}%** | {G('baseline'):.2f}% | {G('greedy'):.2f}% "
                         f"| {wtl('splitrl')} | {wtl('splitrl_best')} "
                         f"| {st.mean(float(r['splitrl_seconds']) for r in g):.2f} / "
                         f"{st.mean(float(r['splitrl_best_seconds']) for r in g):.2f} / "
                         f"{st.mean(float(r['baseline_seconds']) for r in g):.3f} |")
        lines.append("")
        lines.append("Per graph (cost = number of edits; * = proven optimum):")
        lines.append("")
        lines.append("| graph | n | m | exact | heuristic | SplitRL | best-k |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in rows:
            ex = f"{r['exact']}{'*' if r['proven'] == '1' else ''}" if r["exact"] else "-"
            lines.append(f"| {r['graph']} ({r['family']}) | {r['n']} | {r['m']} | {ex} | {r['baseline']} "
                         f"| {r['splitrl']} | {r['splitrl_best']} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / f"real_{tag}.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=("cevs", "twoclub", "splitonly"))
    ap.add_argument("--ckpt", default=None, help="checkpoint, or 'none' for random weights (dry runs)")
    ap.add_argument("--tag", default="n20")
    ap.add_argument("--nmin", type=int, default=20)
    ap.add_argument("--nmax", type=int, default=120)
    ap.add_argument("--exact-seconds", type=float, default=60)
    ap.add_argument("--max-candidates", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=8, help="graphs played together (GPU memory)")
    ap.add_argument("--limit", type=int, default=0, help="first N graphs only (dry runs)")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(args.tag)
    else:
        assert args.problem and args.ckpt, "--problem and --ckpt are needed"
        torch.set_num_threads(2)
        run_problem(args)


if __name__ == "__main__":
    main()
