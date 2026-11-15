"""Checks before the PACE follow-up runs [D52]. CPU only, about a minute.

1. The PACE split (configs/pace_split.json): table of every graph (n, m,
   density, source); the parts are disjoint; 'test' is exactly M3's PACE group
   (n 41-100); no test or reserve graph is a copy (same Weisfeiler-Lehman hash)
   of a training or validation graph.
2. The training mix of a config: per generator spec, sizes, densities, time
   per graph and failures (LFR can fail at small sizes, D27), next to the
   densities of the PACE parts.
Exits with an error if a check fails.
Run: python3 -m experiments.pace_preflight [--config configs/rl_pace_wide.json] [--per-spec 20]
"""
import argparse
import csv
import json
import statistics as st
import sys
import time

import networkx as nx
import numpy as np

from experiments.common import ROOT
from src.generators.pace import PACE_DIR, load_split, pace_graph, pace_instances
from src.rl.runners import sample_graph


def wl(G):
    return nx.weisfeiler_lehman_graph_hash(G, iterations=4)


def check_split():
    ok = True
    split = load_split()                                   # raises if two parts share a graph
    src = {r["file"].replace(".gr", ""): r["original instance"]
           for r in csv.DictReader(open(PACE_DIR / "pace-exact.csv"))}
    print(f"{'part':8s} {'graph':9s} {'n':>4s} {'m':>5s} {'dens':>5s}  source")
    for part, names in split.items():
        for name in names:
            G = pace_graph(name)
            print(f"{part:8s} {name:9s} {G.number_of_nodes():4d} {G.number_of_edges():5d} "
                  f"{nx.density(G):5.3f}  {src[name]}")
    for part, names in split.items():
        ns = [pace_graph(x).number_of_nodes() for x in names]
        print(f"{part}: {len(names)} graphs, n {min(ns)}-{max(ns)}, density "
              f"{st.mean(nx.density(pace_graph(x)) for x in names):.3f} (mean)")
    m3 = {i.name for i in pace_instances(max_n=100) if i.params["n"] >= 41}
    if set(split["test"]) != m3:
        print(f"FAIL: test differs from M3's PACE group: {sorted(set(split['test']) ^ m3)}"); ok = False
    else:
        print(f"ok: test = M3's PACE group ({len(m3)} graphs, n 41-100)")
    seen = {wl(pace_graph(x)): x for x in split["train"] + split["val"]}
    dup = [(x, seen[wl(pace_graph(x))]) for x in split["test"] + split.get("reserve", []) if wl(pace_graph(x)) in seen]
    if dup:
        print(f"FAIL: held-out graphs with the same WL hash as a train/val graph: {dup}"); ok = False
    else:
        print("ok: no test/reserve graph is a copy of a train/val graph (WL hash)")
    return ok


def check_mix(cfg, per_spec):
    ok = True
    rng = np.random.default_rng(12345)
    print(f"\ntraining mix of {cfg['name']} ({per_spec} graphs per spec; one spec per game, uniformly):")
    for spec in cfg["train_graphs"]:
        ns, ds, ts, fails = [], [], [], 0
        for _ in range(per_spec):
            t = time.perf_counter()
            try:
                G = sample_graph(rng, [spec])
            except RuntimeError:
                fails += 1
                continue
            ts.append(time.perf_counter() - t)
            ns.append(G.number_of_nodes()); ds.append(nx.density(G))
        desc = spec["gen"] + ("" if spec["gen"] == "pace" else f" n={spec['n']}")
        if not ns:
            print(f"  {desc:22s} FAIL: all {per_spec} draws failed"); ok = False
            continue
        print(f"  {desc:22s} n {min(ns)}-{max(ns)}, density {st.mean(ds):.2f} [{min(ds):.2f}, {max(ds):.2f}], "
              f"{st.mean(ts):.2f} s/graph, {fails} failed")
        if fails > per_spec // 4:
            print(f"  FAIL: {fails}/{per_spec} draws failed for {spec['gen']}"); ok = False
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_pace_wide.json")
    p.add_argument("--per-spec", type=int, default=20)
    a = p.parse_args()
    ok = check_split()
    ok = check_mix(json.loads((ROOT / a.config).read_text()), a.per_spec) and ok
    print("\nPREFLIGHT " + ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
