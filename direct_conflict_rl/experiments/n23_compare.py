"""N23: SplitRL (CEVS) on the held-out half of the real graphs, before and after
fine-tuning on the other half.

Reads results/real_n21_cevs.csv (the N21 network on all real graphs) and
results/real_n23_cevs.csv (the fine-tuned network on the test half) and writes
results/n23_compare.md. Only graphs in both files count. Reference per graph:
the proven optimum (either run), else the best cost known in either run.
Run: python3 -m experiments.n23_compare
"""
import csv
import statistics as st

from experiments import ROOT, log
from experiments.train import gap, sign_test


def rows(path):
    with open(path, newline="") as f:
        return {r["graph"]: r for r in csv.DictReader(f)}


def num(x):
    return None if x in ("", None) else int(x)


def main():
    R = ROOT / "results"
    old, new = rows(R / "real_n21_cevs.csv"), rows(R / "real_n23_cevs.csv")
    names = [g for g in new if g in old]
    table = []
    for g in names:
        a, b = old[g], new[g]
        t = {"graph": g, "family": b["family"], "n": b["n"], "m": b["m"],
             "before": num(a["splitrl"]), "before_best": num(a["splitrl_best"]),
             "after": num(b["splitrl"]), "after_best": num(b["splitrl_best"]),
             "GHCEVS": num(b["baseline"]), "greedy": num(b["greedy"])}
        proven = [num(r["exact"]) for r in (a, b) if r["proven"] == "1"]
        known = [v for v in (t["before"], t["before_best"], t["after"], t["after_best"], t["GHCEVS"], t["greedy"],
                             num(a["exact"]), num(b["exact"])) if v is not None]
        t["ref"] = min(proven) if proven else min(known)
        t["proven"] = bool(proven)
        table.append(t)
    methods = (("before", "SplitRL before (N21 network, 1 run)"), ("before_best", "SplitRL before, best of 1 + k"),
               ("after", "SplitRL fine-tuned (1 run)"), ("after_best", "SplitRL fine-tuned, best of 1 + k"),
               ("GHCEVS", "GHCEVS"), ("greedy", "in-game greedy"))

    def wtl(t, x, y):
        t = [r for r in t if r[x] is not None and r[y] is not None]
        w = sum(r[x] < r[y] for r in t)
        l = sum(r[x] > r[y] for r in t)
        return f"{w}/{len(t) - w - l}/{l} (p={sign_test(w, l):.3g})"

    out = ["# N23: SplitRL fine-tuned on half of the real graphs, tested on the other half", "",
           "Test graphs: the held-out half of the PACE 2021 exact-track graphs with 20-120 vertices + 4 social networks "
           "(experiments/pace.py). The fine-tuned network never saw them.",
           "Gap = % above the proven optimum, else the best cost known in either run. W/T/L = per graph, lower wins.", ""]
    groups = [("all", table)] + [(f, [r for r in table if r["family"] == f]) for f in sorted({r["family"] for r in table})]
    for gname, t in groups:
        if not t:
            continue
        out += [f"## {gname}: {len(t)} graphs (optimum proven for {sum(r['proven'] for r in t)})", "",
                "| method | gap | mean edits | vs GHCEVS | vs in-game greedy |", "|---|---|---|---|---|"]
        for k, label in methods:
            v = [r for r in t if r[k] is not None]
            if not v:
                continue
            out.append(f"| {label} | {st.mean(gap(r[k], r['ref']) for r in v):.2f}% | {st.mean(r[k] for r in v):.1f} "
                       f"| {wtl(t, k, 'GHCEVS') if k != 'GHCEVS' else ''} | {wtl(t, k, 'greedy') if k != 'greedy' else ''} |")
        out.append("")
    out += ["## Per graph (edits; * = proven optimum)", "",
            "| graph | n | m | ref | before best-k | fine-tuned best-k | GHCEVS | greedy |", "|---|---|---|---|---|---|---|---|"]
    for r in table:
        out.append(f"| {r['graph']} ({r['family']}) | {r['n']} | {r['m']} | {r['ref']}{'*' if r['proven'] else ''} "
                   f"| {r['before_best']} | {r['after_best']} | {r['GHCEVS']} | {r['greedy']} |")
    text = "\n".join(out) + "\n"
    (R / "n23_compare.md").write_text(text)
    print(text)
    log("wrote results/n23_compare.md")


if __name__ == "__main__":
    main()
