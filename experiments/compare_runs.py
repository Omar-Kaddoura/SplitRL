"""Compare two evaluated agents on the same test graphs (e.g. Version A vs B, D46).

Reads results/<a>_eval.csv and results/<b>_eval.csv (written by
experiments.eval_m2; same test section in both configs, so same graphs).
Reference per graph: best answer found by any method in either file.
Run: python3 -m experiments.compare_runs m2 m2b
"""
import argparse
import statistics as st

import numpy as np
from scipy.stats import wilcoxon

from experiments.common import ROOT, load_done

KEYS = ["source", "family", "n", "seed"]
LEARNED = ["learned_h1", "learned_h10", "learned_t1", "learned_t5"]
OTHERS = ["greedy_h1", "greedy_h10", "greedy_t1", "greedy_t5", "ils_t5"]


def test(x, y):
    x, y = np.array(x), np.array(y)
    w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
    try:
        p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
    except ValueError:
        p = float("nan")
    return f"{w:3d} / {t:3d} / {l:3d}   p = {p:.3g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    a = p.parse_args()
    A = {k: r for k, r in load_done(ROOT / f"results/{a.a}_eval.csv", KEYS).items() if not r.get("error")}
    B = {k: r for k, r in load_done(ROOT / f"results/{a.b}_eval.csv", KEYS).items() if not r.get("error")}
    common = sorted(set(A) & set(B))
    print(f"{len(common)} graphs in both runs")
    if not common:
        return
    best = {k: min(int(A[k]["best_known"]), int(B[k]["best_known"])) for k in common}
    gap = lambda r, c, k: 100 * (int(r[c]) - best[k]) / max(best[k], 1)
    group = lambda k: k[1] if k[0] == "test" else ("PACE (unseen)" if k[1].startswith("pace:") else k[1] + " (unseen)")
    cols = [(a.a, c) for c in LEARNED] + [(a.b, c) for c in LEARNED] + [(a.b, c) for c in OTHERS]
    runs = {a.a: A, a.b: B}
    print("\n% above the best answer in either run (mean; lower is better)")
    print(f"{'group':20s} {'#':>3s} " + " ".join(f"{(r + ':' + c.replace('learned_', ''))[:13]:>13s}" for r, c in cols))
    for g in sorted({group(k) for k in common}) + ["ALL"]:
        ks = common if g == "ALL" else [k for k in common if group(k) == g]
        print(f"{g:20s} {len(ks):3d} " + " ".join(f"{st.mean(gap(runs[r][k], c, k) for k in ks):13.2f}" for r, c in cols))
    print(f"\nHead-to-head: wins / ties / losses for the first, Wilcoxon p-value")
    for c in LEARNED:
        print(f"  {a.b}:{c:12s} vs {a.a}:{c:12s}: " + test([int(B[k][c]) for k in common], [int(A[k][c]) for k in common]))
    for c, o in [("learned_h1", "greedy_h1"), ("learned_h10", "greedy_h10"),
                 ("learned_t1", "greedy_t1"), ("learned_t5", "greedy_t5"), ("learned_t5", "ils_t5")]:
        print(f"  {a.b}:{c:12s} vs {o:17s}: " + test([int(B[k][c]) for k in common], [int(B[k][o]) for k in common]))
    for run, R in runs.items():
        if "learned_t1_steps" in R[common[0]]:
            print(f"  steps in 1 s ({run}): learned {st.mean(float(R[k]['learned_t1_steps']) for k in common):.0f}, "
                  f"greedy {st.mean(float(R[k]['greedy_t1_steps']) for k in common):.0f}")


if __name__ == "__main__":
    main()
