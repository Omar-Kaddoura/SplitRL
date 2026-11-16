"""
Q-network for the direct conflict game (checkpoint M1, decision N16).

Input: one observation per graph (ConflictEnv.observe). Output: one Q-value
per candidate operation = the network's estimate of minus the remaining cost
(scaled by the number of original edges) after taking that operation.

  1. Vertex encoder   h_v = ReLU(W x_v)                       x_v: 6 vertex features
  2. Message passing  R rounds of
                      h_v <- LayerNorm(h_v + ReLU(W_self h_v + W_nb mean_{y ~ v} h_y))
  3. Graph summary    s = [mean_v h_v, ReLU(W_g glob)]         glob: 5 global features
  4. Candidate score  for an operation on vertices (a, b):
                      z = [h_a + h_b, h_a * h_b, role, emb(type) + ReLU(W_f feat), s]
                      role = h_a for a split (a = the vertex that is split), 0 otherwise,
                      so add/delete are symmetric in a, b and a split is not.
                      A = MLP(z)
  5. Dueling head     Q = V(s) + A - mean over the graph's candidates of A

No vertex ids enter the network, so relabelling the vertices does not change
the Q-values (tested). Several graphs are processed together as one disjoint
graph; the segment helpers below keep them apart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_conflict_rl.env import N_CAND_FEATURES, N_GLOBAL, N_NODE_FEATURES, SPLIT


def compact(obs):
    """Keep only what the network needs (this is what the replay memory stores)."""
    c = obs["cand"]
    return {"x": obs["x"], "edges": obs["edges"], "glob": obs["glob"],
            "kind": c.kind.astype(np.int64), "a": c.a, "b": c.b, "feat": c.feat}


@dataclass
class Batch:
    x: torch.Tensor          # [N, F] vertices of all graphs
    edges: torch.Tensor      # [2, E] both directions, offset per graph
    node_graph: torch.Tensor # [N] graph index of each vertex
    glob: torch.Tensor       # [B, G]
    kind: torch.Tensor       # [K] candidates of all graphs
    a: torch.Tensor          # [K] vertex index (offset)
    b: torch.Tensor          # [K]
    feat: torch.Tensor       # [K, C]
    cand_graph: torch.Tensor # [K] graph index of each candidate
    cand_ptr: list           # candidate offsets, len B + 1

    @property
    def num_graphs(self):
        return len(self.cand_ptr) - 1


def collate(obs_list, device="cpu") -> Batch:
    xs, edges, ng, glob, kind, a, b, feat, cg = [], [], [], [], [], [], [], [], []
    noff, cptr = 0, [0]
    for i, o in enumerate(obs_list):
        n, k = o["x"].shape[0], len(o["kind"])
        xs.append(o["x"])
        edges.append(o["edges"] + noff)
        ng.append(np.full(n, i, dtype=np.int64))
        glob.append(o["glob"])
        kind.append(o["kind"])
        a.append(o["a"] + noff)
        b.append(o["b"] + noff)
        feat.append(o["feat"])
        cg.append(np.full(k, i, dtype=np.int64))
        noff += n
        cptr.append(cptr[-1] + k)
    t = lambda arrs, dt: torch.as_tensor(np.concatenate(arrs), dtype=dt, device=device)
    return Batch(x=t(xs, torch.float32),
                 edges=torch.as_tensor(np.concatenate(edges, 1), dtype=torch.long, device=device),
                 node_graph=t(ng, torch.long),
                 glob=torch.as_tensor(np.stack(glob), dtype=torch.float32, device=device),
                 kind=t(kind, torch.long), a=t(a, torch.long), b=t(b, torch.long),
                 feat=t(feat, torch.float32), cand_graph=t(cg, torch.long), cand_ptr=cptr)


# ------------------------------------------------------------ segment helpers
def seg_mean(values, index, num):
    """Mean of rows of `values` per segment (index = segment of each row)."""
    shape = (num,) + tuple(values.shape[1:])
    s = torch.zeros(shape, device=values.device, dtype=values.dtype).index_add_(0, index, values)
    c = torch.zeros(num, device=values.device, dtype=values.dtype).index_add_(
        0, index, torch.ones_like(index, dtype=values.dtype)).clamp(min=1)
    return s / c.view(-1, *([1] * (values.dim() - 1)))


def seg_argmax(q, index, num):
    """Global position of the largest value in each segment (first one on ties).
    Every segment must be non-empty."""
    mx = torch.full((num,), -torch.inf, device=q.device, dtype=q.dtype).scatter_reduce(
        0, index, q, reduce="amax", include_self=True)
    pos = torch.arange(len(q), device=q.device)
    big = torch.full_like(pos, len(q))
    cand = torch.where(q >= mx[index], pos, big)
    return torch.full((num,), len(q), device=q.device, dtype=pos.dtype).scatter_reduce(
        0, index, cand, reduce="amin", include_self=True)


class QNet(nn.Module):
    def __init__(self, hidden=64, rounds=3):
        super().__init__()
        h = hidden
        self.inp = nn.Linear(N_NODE_FEATURES, h)
        self.self_w = nn.ModuleList(nn.Linear(h, h) for _ in range(rounds))
        self.nb_w = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in range(rounds))
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in range(rounds))
        self.glob = nn.Linear(N_GLOBAL, h)
        self.kind = nn.Embedding(3, h)
        self.feat = nn.Linear(N_CAND_FEATURES, h)
        self.adv = nn.Sequential(nn.Linear(6 * h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.val = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, g: Batch) -> torch.Tensor:
        """Q-value per candidate, shape [K]."""
        n, B = g.x.shape[0], g.num_graphs
        h = F.relu(self.inp(g.x))
        src, dst = g.edges[0], g.edges[1]
        for W_s, W_n, norm in zip(self.self_w, self.nb_w, self.norms):
            msg = seg_mean(h[src], dst, n)                       # mean over neighbours
            h = norm(h + F.relu(W_s(h) + W_n(msg)))
        s = torch.cat([seg_mean(h, g.node_graph, B), F.relu(self.glob(g.glob))], 1)   # [B, 2h]
        ha, hb = h[g.a], h[g.b]
        role = ha * (g.kind == SPLIT).unsqueeze(1).to(ha.dtype)
        z = torch.cat([ha + hb, ha * hb, role, self.kind(g.kind) + F.relu(self.feat(g.feat)),
                       s[g.cand_graph]], 1)
        adv = self.adv(z).squeeze(1)
        val = self.val(s).squeeze(1)
        return val[g.cand_graph] + adv - seg_mean(adv, g.cand_graph, B)[g.cand_graph]
