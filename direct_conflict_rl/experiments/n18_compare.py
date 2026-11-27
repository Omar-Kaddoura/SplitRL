"""N18: one agent design, three problems. Collects the M1-size results per problem.

Reads results/m1_summary.csv (CEVS, N16) and results/m1_{splitonly,twoclub}[_fromcevs]_*.csv
and writes results/n18_compare.md:
  1. per problem and start (random weights / from the CEVS network): learned,
     greedy, best of 6 greedy and the problem's baseline (gap to the proven
     optimum, else to the best cost known), wins/ties/losses, pass;
  2. validation curves of fresh vs from-CEVS per problem (does knowledge
     transfer between problems?), and paired fresh vs from-CEVS on the test graphs.
Run: python3 -m experiments.n18_compare
"""
import csv

from experiments import ROOT, log
from experiments.train import sign_test

RUNS = [("cevs", "m1", "random weights"),
        ("splitonly", "m1_splitonly", "random weights"),
        ("splitonly", "m1_splitonly_fromcevs", "CEVS network"),
        ("twoclub", "m1_twoclub", "random weights"),
        ("twoclub", "m1_twoclub_fromcevs", "CEVS network")]


def rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    R = ROOT / "results"
    out = ["# One agent design, three problems (N18)", "",
           "Gaps: % above the proven optimum, else above the best cost known. W/T/L: learned vs the other player per test graph.", "",
           "| problem | start | learned | greedy | greedy best-6 | baseline | vs greedy W/T/L (p) | vs best-6 | vs baseline | proven | pass |",
           "|" + "---|" * 11]
    for problem, name, start in RUNS:
        s = (rows(R / f"{name}_summary.csv") or [None])[0]
        if not s:
            continue
        base = s.get("baseline", "GHCEVS")
        bgap = s.get("baseline_gap", s.get("ghcevs_gap"))
        vsb = s.get("vs_baseline", s.get("vs_ghcevs"))
        out.append(f"| {problem} | {start} | {s['learned_gap']} | {s['greedy_gap']} | {s['greedy_best6_gap']} "
                   f"| {bgap} ({base}) | {s['vs_greedy']} ({s['vs_greedy_p']}) | {s['vs_greedy_best6']} | {vsb} "
                   f"| {s.get('proven_optimal', s['graphs'])} | {s.get('M1_pass')} |")
    out.append("")
    for problem in ("splitonly", "twoclub"):
        fresh = rows(R / f"m1_{problem}_curve.csv")
        warm = rows(R / f"m1_{problem}_fromcevs_curve.csv")
        if not (fresh or warm):
            continue
        out += [f"## {problem}: validation gap (%) during training", "",
                "| minute | random weights | from CEVS | greedy |", "|---|---|---|---|"]
        for i in range(max(len(fresh), len(warm))):
            f = fresh[i] if i < len(fresh) else {}
            w = warm[i] if i < len(warm) else {}
            out.append(f"| {f.get('minutes') or w.get('minutes')} | {f.get('val_gap', '')} | {w.get('val_gap', '')} "
                       f"| {f.get('greedy_gap') or w.get('greedy_gap')} |")
        a, b = rows(R / f"m1_{problem}_fromcevs_test.csv"), rows(R / f"m1_{problem}_test.csv")
        if a and b and len(a) == len(b):
            w = sum(int(x["learned"]) < int(y["learned"]) for x, y in zip(a, b))
            l = sum(int(x["learned"]) > int(y["learned"]) for x, y in zip(a, b))
            out.append(f"\nFrom CEVS vs random weights, per test graph: {w}/{len(a) - w - l}/{l} "
                       f"(p={sign_test(w, l):.4f})")
        out.append("")
    text = "\n".join(out) + "\n"
    (R / "n18_compare.md").write_text(text)
    print(text)
    log("wrote results/n18_compare.md")


if __name__ == "__main__":
    main()
