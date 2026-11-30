"""N20: one graph condition (overlapping clusters) for all three problems.

Reads results/n20_{problem}[_big]_summary.csv / _test.csv / _curve.csv and
writes results/n20_compare.md:
  1. per problem and size: learned (one greedy run of the network), learned
     best of 1 + k sampled runs, the in-game greedy, the problem's baseline
     heuristic (and for split-only the randomised clique cover given the same
     time as learned best-of-k), per-graph W/T/L with sign-test p, seconds per graph;
  2. the same on the graphs the exact method did not solve within its limit;
  3. validation curves during training.
Gaps: % above the proven optimum, else above the best cost known.
Run: python3 -m experiments.n20_compare
"""
import csv

from experiments import ROOT, log
from experiments.train import sign_test

PROBLEMS = ("cevs", "splitonly", "twoclub")
SIZES = (("", "30-60 (trained)"), ("_big", "60-120 (not trained)"))


def rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def wtl(t, mine, other):
    t = [r for r in t if r.get(mine, "") != "" and r.get(other, "") != ""]
    w = sum(int(r[mine]) < int(r[other]) for r in t)
    l = sum(int(r[mine]) > int(r[other]) for r in t)
    return f"{w}/{len(t) - w - l}/{l} (p={sign_test(w, l):.3g})"


def main():
    R = ROOT / "results"
    out = ["# N20: one RL framework, three problems, overlapping-cluster graphs", "",
           "Graphs: planted overlapping clusters (size 5-10, overlap 0.2-0.4, 10-20% of in-cluster edges missing, "
           "0.5-1.5 noise edges per vertex). Trained at 30-60 vertices; 60-120 = the same network, not trained at that size.",
           "Gaps: % above the proven optimum, else above the best cost known. W/T/L = per graph, lower cost wins.",
           "learned = one greedy run of the network; best-k = best of that run and k sampled runs.", "",
           "| problem | vertices | graphs (exact solved) | learned | best-k | in-game greedy | baseline "
           "| learned vs baseline | best-k vs baseline | s/graph learned / best-k / baseline |",
           "|" + "---|" * 10]
    for p in PROBLEMS:
        for suffix, size in SIZES:
            s = (rows(R / f"n20_{p}{suffix}_summary.csv") or [None])[0]
            if not s:
                out.append(f"| {p} | {size} | missing | | | | | | | |")
                continue
            out.append(
                f"| {p} | {size} | {s['graphs']} ({s['proven_optimal']}) | {s['learned_gap']} "
                f"| **{s.get('learned_best_gap', '')}** (k={s.get('samples', '')}) | {s['greedy_gap']} "
                f"| {s['baseline_gap']} ({s['baseline']}) | {s['vs_baseline']} (p={s['vs_baseline_p']}) "
                f"| {s.get('best_vs_baseline', '')} (p={s.get('best_vs_baseline_p', '')}) "
                f"| {s['learned_seconds_per_graph']} / {s.get('learned_best_seconds_per_graph', '')} "
                f"/ {s['baseline_seconds_per_graph']} |")
    out += ["", "## Split-only: randomised clique cover with the same time per graph as learned best-k", ""]
    for suffix, size in SIZES:
        s = (rows(R / f"n20_splitonly{suffix}_summary.csv") or [None])[0]
        if s and s.get("baseline_rnd_gap", "") != "":
            out.append(f"- {size}: randomised cover {s['baseline_rnd_gap']}% vs learned best-k "
                       f"{s['learned_best_gap']}%; best-k vs randomised cover {s['best_vs_baseline_rnd']} "
                       f"(p={s['best_vs_baseline_rnd_p']})")
    out += ["", "## Graphs the exact method did not solve within its limit (2-club: no exact method)", ""]
    for p in PROBLEMS:
        for suffix, size in SIZES:
            t = [r for r in rows(R / f"n20_{p}{suffix}_test.csv") if r["proven"] == "0"]
            if t:
                out.append(f"- {p} {size}: {len(t)} graphs; learned vs baseline {wtl(t, 'learned', 'baseline')}; "
                           f"best-k vs baseline {wtl(t, 'learned_best', 'baseline')}")
    out += ["", "## Validation gap (%) during training at 30-60 vertices (reference: best of greedy, random, baseline)", "",
            "| eval | cevs | splitonly | twoclub |", "|---|---|---|---|"]
    curves = {p: rows(R / f"n20_{p}_curve.csv") for p in PROBLEMS}
    for i in range(max((len(c) for c in curves.values()), default=0)):
        cells = [f"{c[i]['val_gap']} (min {c[i]['minutes']}, {c[i]['env_steps']} steps)" if i < len(c) else ""
                 for c in (curves[p] for p in PROBLEMS)]
        out.append(f"| {i} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    (R / "n20_compare.md").write_text(text)
    print(text)
    log("wrote results/n20_compare.md")


if __name__ == "__main__":
    main()
