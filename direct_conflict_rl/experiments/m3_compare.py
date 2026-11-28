"""M3 (N19): the three problems at 50-100 vertices (fine-tuned) and 100-200 (zero-shot).

Reads results/m3_{problem}[_large]_summary.csv and _test.csv and writes
results/m3_compare.md: per problem and size, learned / greedy / baseline gap
(to the proven optimum, else the best cost known), learned vs baseline and vs
greedy per graph, how many optima were proven, and seconds per graph.
Run: python3 -m experiments.m3_compare
"""
import csv

from experiments import ROOT, log

PROBLEMS = ("cevs", "splitonly", "twoclub")


def rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    R = ROOT / "results"
    out = ["# M3: bigger graphs (N19)", "",
           "50-100: fine-tuned 75 min from the best earlier network. 100-200: that network as it is (no training at that size).",
           "Gaps: % above the proven optimum, else above the best cost known (every player and the ILP's best solution).",
           "W/T/L: learned vs the other player per test graph (lower cost wins); p = two-sided sign test.", "",
           "| problem | vertices | graphs (proven) | learned | greedy | greedy best-2 | baseline | learned vs baseline W/T/L (p) "
           "| vs greedy W/T/L (p) | s/graph learned | s/graph baseline | pass |",
           "|" + "---|" * 12]
    for p in PROBLEMS:
        for suffix, size in (("", "50-100"), ("_large", "100-200")):
            s = (rows(R / f"m3_{p}{suffix}_summary.csv") or [None])[0]
            if not s:
                out.append(f"| {p} | {size} | missing | | | | | | | | | |")
                continue
            out.append(f"| {p} | {size} (avg n {s.get('n_mean')}, m {s.get('m_mean')}) | {s['graphs']} ({s['proven_optimal']}) "
                       f"| **{s['learned_gap']}** | {s['greedy_gap']} | {s['greedy_best6_gap']} "
                       f"| {s['baseline_gap']} ({s['baseline']}) | {s['vs_baseline']} ({s['vs_baseline_p']}) "
                       f"| {s['vs_greedy']} ({s['vs_greedy_p']}) | {s['learned_seconds_per_graph']} "
                       f"| {s.get('baseline_seconds_per_graph', '')} | {s.get('M3_pass')} |")
    out += ["", "## Validation gap (%) during fine-tuning at 50-100 vertices", "",
            "| minute | cevs | splitonly | twoclub |", "|---|---|---|---|"]
    curves = {p: rows(R / f"m3_{p}_curve.csv") for p in PROBLEMS}
    for i in range(max(len(c) for c in curves.values()) if any(curves.values()) else 0):
        cells = []
        for p in PROBLEMS:
            c = curves[p]
            cells.append(f"{c[i]['val_gap']} (min {c[i]['minutes']})" if i < len(c) else "")
        out.append("| " + str(i) + " | " + " | ".join(cells) + " |")
    out += ["", "## Learned vs baseline on the graphs without a proven optimum (where exact methods stop)", ""]
    for p in PROBLEMS:
        for suffix, size in (("", "50-100"), ("_large", "100-200")):
            t = [r for r in rows(R / f"m3_{p}{suffix}_test.csv") if r["proven"] == "0"]
            if not t:
                continue
            w = sum(int(r["learned"]) < int(r["baseline"]) for r in t)
            l = sum(int(r["learned"]) > int(r["baseline"]) for r in t)
            out.append(f"- {p} {size}: {len(t)} graphs unsolved by the exact method; learned vs baseline {w}/{len(t) - w - l}/{l}")
    text = "\n".join(out) + "\n"
    (R / "m3_compare.md").write_text(text)
    print(text)
    log("wrote results/m3_compare.md")


if __name__ == "__main__":
    main()
