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


def lfr(N, k, maxk, mu, minc, maxc, on, om=2, t1=2.0, t2=1.0, seed=0, timeout=20,
        attempts=5) -> Instance:
    """
    N, k, maxk  number of nodes, average and maximum degree
    mu          topological mixing parameter (fraction of edges leaving a community)
    minc, maxc  community size range
    on, om      number of overlapping nodes and their memberships
    t1, t2      degree and community-size power-law exponents (LFR defaults)

    LFR can loop forever when its constraints are hard to meet (small N). Each
    attempt is stopped after `timeout` s and retried with the next seed of a
    fixed list [D27]; the LFR seed actually used is stored in params.
    """
    if not BINARY.exists():
        raise FileNotFoundError(f"{BINARY} missing; run: bash scripts/build_lfr.sh")
    lfr_seeds = [seed + 1] + [1_000_003 * (seed + 1) + t for t in range(1, attempts)]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for lfr_seed in lfr_seeds:
            (d / "seed.txt").write_text(f"{lfr_seed}\n")   # LFR's RNG needs a seed > 0
            args = [str(BINARY), "-N", N, "-k", k, "-maxk", maxk, "-mut", mu, "-muw", mu,
                    "-minc", minc, "-maxc", maxc, "-on", on, "-om", om, "-t1", t1, "-t2", t2,
                    "-name", "net", "-seed", "seed.txt"]
            try:
                r = subprocess.run([str(a) for a in args], cwd=d, capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL, timeout=timeout)
            except subprocess.TimeoutExpired:
                continue                                  # hung: try the next seed
            if r.returncode == 0 and (d / "net.nse").exists():
                break
        else:
            raise RuntimeError(f"LFR failed or hung for all {attempts} seeds {lfr_seeds} "
                               f"(N={N}, timeout={timeout}s each)")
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
    params = dict(N=N, k=k, maxk=maxk, mu=mu, minc=minc, maxc=maxc, on=on, om=om, t1=t1, t2=t2,
                  lfr_seed=lfr_seed)
    return Instance(f"lfr_n{N}_s{seed}", "lfr", seed, params, G, comms,
                    k_upper=len(ops) if ops is not None else None, cert_ops=ops)
