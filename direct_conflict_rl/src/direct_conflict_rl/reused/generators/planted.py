"""
Planted overlapping clusters + noise. Ground truth and an upper bound on
k are known (see base.certificate).
"""
from __future__ import annotations

import random

import networkx as nx

from direct_conflict_rl.reused.generators.base import Instance, certificate, union_of_cliques


def planted(n, smin, smax, overlap, om=2, p_del=0.0, p_add=0.0, seed=0, noise_deg=None) -> Instance:
    """
    n         number of (original) vertices
    smin,smax primary cluster sizes are uniform in [smin, smax] (smin >= 2)
    overlap   fraction of vertices that get om memberships (others get 1)
    om        memberships of an overlapping vertex
    p_del     each within-cluster edge is removed with this probability
    p_add     each other pair is joined with this probability
    noise_deg if given, p_add = noise_deg / (n - 1): about noise_deg noise edges
              per vertex at every size (a fixed p_add makes big graphs mostly noise)
              [direct_conflict_rl N20]
    """
    assert 2 <= smin <= smax
    if noise_deg is not None:
        p_add = noise_deg / max(1, n - 1)
    rng = random.Random(seed)
    # 1. primary partition into clusters of size in [smin, smax]
    order = list(range(n))
    rng.shuffle(order)
    comms, i = [], 0
    while i < n:
        s = rng.randint(smin, smax)
        comms.append(set(order[i:i + s]))
        i += s
    if len(comms) > 1 and len(comms[-1]) < smin:     # merge a short tail
        tail = comms.pop()
        comms[-1] |= tail
    # 2. extra memberships for overlapping vertices
    om = min(om, len(comms))
    for v in rng.sample(range(n), round(overlap * n)):
        others = [c for c in range(len(comms)) if v not in comms[c]]
        for c in rng.sample(others, om - 1):
            comms[c].add(v)
    comms = list(dict.fromkeys(frozenset(C) for C in comms))  # drop duplicates
    # 3. noise
    U = union_of_cliques(n, comms)
    G = nx.Graph(U)
    for a in range(n):
        for b in range(a + 1, n):
            if U.has_edge(a, b):
                if rng.random() < p_del:
                    G.remove_edge(a, b)
            elif rng.random() < p_add:
                G.add_edge(a, b)
    ops = certificate(G, comms)
    params = dict(n=n, smin=smin, smax=smax, overlap=overlap, om=om, p_del=p_del, p_add=p_add,
                  noise_deg=noise_deg)
    return Instance(name=f"planted_n{n}_s{seed}", family="planted", seed=seed, params=params,
                    graph=G, communities=comms, k_upper=len(ops), cert_ops=ops)
