"""
LFR benchmark with overlapping communities, via the extended C++ code by
Lancichinetti & Fortunato (the one used by Abu-Khzam, Isenmann, Thoumi 2024):
https://github.com/eXascaleInfolab/LFR-Benchmark_UndirWeightOvp
Build once with `bash scripts/build_lfr.sh`. Edge weights are ignored.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import networkx as nx

from src.generators.base import Instance, certificate

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "third_party" / "lfr_ovp" / "lfrbench_udwov"


def lfr(N, k, maxk, mu, minc, maxc, on, om=2, t1=2.0, t2=1.0, seed=0, timeout=60) -> Instance:
    """
    N, k, maxk  number of nodes, average and maximum degree
    mu          topological mixing parameter (fraction of edges leaving a community)
    minc, maxc  community size range
    on, om      number of overlapping nodes and their memberships
    t1, t2      degree and community-size power-law exponents (LFR defaults)
    """
    if not BINARY.exists():
        raise FileNotFoundError(f"{BINARY} missing; run: bash scripts/build_lfr.sh")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "seed.txt").write_text(f"{seed + 1}\n")   # LFR's RNG needs a seed > 0
        args = [str(BINARY), "-N", N, "-k", k, "-maxk", maxk, "-mut", mu, "-muw", mu,
                "-minc", minc, "-maxc", maxc, "-on", on, "-om", om, "-t1", t1, "-t2", t2,
                "-name", "net", "-seed", "seed.txt"]
        r = subprocess.run([str(a) for a in args], cwd=d, capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode != 0 or not (d / "net.nse").exists():
            raise RuntimeError(f"LFR failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        G = nx.empty_graph(N)
        for line in (d / "net.nse").read_text().splitlines():
            if line and not line.startswith("#"):
                a, b = line.split()[:2]
                if a != b:
                    G.add_edge(int(a) - 1, int(b) - 1)
        comms = {}
        for line in (d / "net.nmc").read_text().splitlines():
            parts = line.split()
            if parts and not line.startswith("#"):
                for c in parts[1:]:
                    comms.setdefault(int(c), set()).add(int(parts[0]) - 1)
    comms = list(dict.fromkeys(frozenset(C) for _, C in sorted(comms.items())))
    ops = certificate(G, comms) if all(len(C) >= 2 for C in comms) else None
    params = dict(N=N, k=k, maxk=maxk, mu=mu, minc=minc, maxc=maxc, on=on, om=om, t1=t1, t2=t2)
    return Instance(f"lfr_n{N}_s{seed}", "lfr", seed, params, G, comms,
                    k_upper=len(ops) if ops is not None else None, cert_ops=ops)
