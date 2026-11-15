"""
PACE 2021 Cluster Editing instances (exact track), fetched by
scripts/get_pace2021.sh. Format: "p cep n m", then one edge "u v" per line,
vertices numbered from 1.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import networkx as nx

from src.generators.base import Instance

ROOT = Path(__file__).resolve().parents[2]
PACE_DIR = ROOT / "data" / "pace2021"
SPLIT_FILE = ROOT / "configs" / "pace_split.json"


def read_gr(path) -> nx.Graph:
    G = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("c"):
            continue
        parts = line.split()
        if parts[0] == "p":
            G = nx.empty_graph(int(parts[2]))
            continue
        a, b = int(parts[0]) - 1, int(parts[1]) - 1
        if a != b:
            G.add_edge(a, b)
    return G


def pace_instances(max_n=None, min_density=0.0):
    """Exact-track instances as Instances, smallest first."""
    meta = PACE_DIR / "pace-exact.csv"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} missing; run: bash scripts/get_pace2021.sh")
    out = []
    with open(meta) as f:
        for r in csv.DictReader(f):
            n, m = int(r["n"]), int(r["m"])
            dens = 2 * m / (n * (n - 1)) if n > 1 else 0.0
            if (max_n and n > max_n) or dens < min_density:
                continue
            out.append((n, r["file"], r["original instance"], dens))
    for n, name, src, dens in sorted(out):
        G = read_gr(PACE_DIR / "exact" / name)
        yield Instance(name=name.replace(".gr", ""), family="pace", seed=0,
                       params=dict(n=n, m=G.number_of_edges(), density=round(dens, 3), source=src), graph=G)


def load_split(path=SPLIT_FILE):
    """{"train": [...], "val": [...], "test": [...], "reserve": [...]} of instance
    names (configs/pace_split.json, D52). Fails if two parts share a graph."""
    d = {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}
    seen = {}
    for part, names in d.items():
        for name in names:
            if name in seen:
                raise ValueError(f"{name} is in both '{seen[name]}' and '{part}'")
            seen[name] = part
    return d


@lru_cache(maxsize=None)
def pace_graph(name) -> nx.Graph:
    """One exact-track graph by name, e.g. 'exact014' (cached; do not modify it)."""
    path = PACE_DIR / "exact" / f"{name}.gr"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: bash scripts/get_pace2021.sh")
    return read_gr(path)
