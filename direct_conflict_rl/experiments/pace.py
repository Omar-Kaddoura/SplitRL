"""PACE 2021 Cluster Editing exact-track graphs (N22, N23): loading and the fixed
train / test split.

The graphs are fetched by ../ghcevs_improvement/scripts/get_pace2021.sh (not in
git, licence). N23 split: the graphs with nmin <= n <= nmax, ordered by
(n, m, file), alternate test, train, test, ... so both halves cover the same
sizes. The four social networks of real_eval are always test graphs.
"""
import csv

import networkx as nx

from experiments import ROOT

PACE = ROOT.parent / "ghcevs_improvement" / "data" / "pace2021"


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


def split_of(i):
    """Split of the i-th graph in (n, m, file) order."""
    return "test" if i % 2 == 0 else "train"


N24_VAL = (2, 7, 12, 17, 22, 26)      # positions in the train half (by size) kept for validation


def n24_split():
    """N24: the 27 train-half graphs (20-120 vertices) split again: 21 for the
    training data, 6 (spread over the sizes) for validation. The test half is
    not touched."""
    train = pace_graphs(20, 120, "train")
    return ([g for i, g in enumerate(train) if i not in N24_VAL],
            [g for i, g in enumerate(train) if i in N24_VAL])


def pace_graphs(nmin, nmax, split="all"):
    """[(name, family, G)] of the exact track with nmin <= n <= nmax in the given
    split ('all', 'train' or 'test'), in (n, m, file) order."""
    with open(PACE / "pace-exact.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if nmin <= int(r["n"]) <= nmax]
    rows.sort(key=lambda r: (int(r["n"]), int(r["m"]), r["file"]))
    out = []
    for i, r in enumerate(rows):
        if split not in ("all", split_of(i)):
            continue
        fam = r["original instance"].split("/")[2].replace("_converted", "").replace("_", "-")
        out.append((r["file"].replace(".gr", ""), f"PACE {fam}", load_gr(PACE / "exact" / r["file"])))
    return out


# N25: big dense graphs, all larger than anything SplitRL trained on (<= 120 vertices):
# 121-160 vertices, 30-72% of all vertex pairs are edges.
DENSE = ["exact059", "exact064", "exact068", "exact074", "exact087"]


def dense_graphs():
    """[(name, family, G)] of the N25 big dense graphs."""
    out = [(nm, f, G) for nm, f, G in pace_graphs(121, 160) if nm in DENSE]
    assert [nm for nm, _, _ in out] == DENSE, out
    return out
