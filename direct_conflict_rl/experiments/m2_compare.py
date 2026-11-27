"""M2 (decision N17): fresh start vs start from M1 vs M1 zero-shot, on the same graphs.

Reads results/m2_{fresh,warm,zeroshot}_*.csv and writes results/m2_compare.md:
  1. learning curves side by side (validation gap per 10 min of training);
  2. minutes until each arm first matches the greedy player on validation;
  3. the test summaries (gap, wins/ties/losses vs greedy, GHCEVS, pass);
  4. warm vs fresh per test graph (paired, sign test), zero-shot vs both.
Run: python3 -m experiments.m2_compare
"""
import csv

from experiments import ROOT, log
from experiments.train import sign_test

ARMS = ("fresh", "warm", "zeroshot")


def rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    R = ROOT / "results"
    curve = {a: rows(R / f"m2_{a}_curve.csv") for a in ("fresh", "warm")}
    summ = {a: (rows(R / f"m2_{a}_summary.csv") or [None])[0] for a in ARMS}
    tests = {a: rows(R / f"m2_{a}_test.csv") for a in ARMS}
    out = ["# M2: fresh start vs start from M1 (N17)", ""]

    out += ["## Validation gap during training (%, lower is better)", "",
            "| minute | fresh | warm (from M1) | greedy |", "|---|---|---|---|"]
    n = max(len(c) for c in curve.values())
    for i in range(n):
        f = curve["fresh"][i] if i < len(curve["fresh"]) else {}
        w = curve["warm"][i] if i < len(curve["warm"]) else {}
        minute = f.get("minutes") or w.get("minutes")
        greedy = f.get("greedy_gap") or w.get("greedy_gap")
        out.append(f"| {minute} | {f.get('val_gap', '')} | {w.get('val_gap', '')} | {greedy} |")
    out.append("")
    for a, c in curve.items():
        hit = next((r for r in c if float(r["val_gap"]) <= float(r["greedy_gap"])), None)
        best = min(c, key=lambda r: float(r["val_gap"])) if c else None
        out.append(f"- **{a}**: matches greedy on validation at "
                   f"{hit['minutes'] + ' min' if hit else 'never'}; best val gap "
                   f"{best['val_gap'] + '% at ' + best['minutes'] + ' min' if best else '-'}")
    out.append("")

    out += ["## Test (100 graphs, 20-40 vertices)", "",
            "| arm | start | learned gap | greedy gap | greedy best-6 gap | GHCEVS gap | vs greedy W/T/L (p) "
            "| vs greedy best-6 | vs GHCEVS | proven optima | M2 pass |", "|" + "---|" * 11]
    for a in ARMS:
        s = summ[a]
        if s:
            s.setdefault("ghcevs_gap", s.get("baseline_gap"))
            s.setdefault("vs_ghcevs", s.get("vs_baseline"))
            out.append(f"| {a} | {s['start']} | {s['learned_gap']} | {s['greedy_gap']} | {s['greedy_best6_gap']} "
                       f"| {s['ghcevs_gap']} | {s['vs_greedy']} ({s['vs_greedy_p']}) | {s['vs_greedy_best6']} "
                       f"| {s['vs_ghcevs']} | {s['proven_optimal']} | {s['M2_pass']} |")
    out.append("")

    def paired(a, b):
        if not (tests[a] and tests[b]) or len(tests[a]) != len(tests[b]):
            return None
        w = sum(int(x["learned"]) < int(y["learned"]) for x, y in zip(tests[a], tests[b]))
        l = sum(int(x["learned"]) > int(y["learned"]) for x, y in zip(tests[a], tests[b]))
        return f"{w}/{len(tests[a]) - w - l}/{l} (p={sign_test(w, l):.4f})"

    out += ["## Paired per test graph (W/T/L of the first arm; lower cost wins)", ""]
    for a, b in (("warm", "fresh"), ("fresh", "zeroshot"), ("warm", "zeroshot")):
        p = paired(a, b)
        if p:
            out.append(f"- {a} vs {b}: {p}")
    text = "\n".join(out) + "\n"
    (R / "m2_compare.md").write_text(text)
    print(text)
    log("wrote results/m2_compare.md")


if __name__ == "__main__":
    main()
