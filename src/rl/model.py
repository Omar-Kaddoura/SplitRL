"""
Q-network for the vertex-splitting game (Phase 2, M1) [D41].

A graph neural network in plain PyTorch (no PyTorch Geometric needed):
  h0 = ReLU(W_in x_v)
  K = 2 rounds:  h <- ReLU(W_self h_v + W_orig mean_{u ~orig v} h_u + W_same mean_{u ~same v} h_u)
two edge types = original edges and same-cluster links (the "bilevel" idea of
Li et al., TNNLS 2025). Dueling head (Wang et al. 2016):
  Q(s, v) = V(s) + A(s, v) - mean_{valid u} A(s, u),
with V from [mean-pooled h, embedded global features] and A from
[h_v, that graph summary]. Vertices without a move are masked out.
Several graphs are processed together as one disjoint batch.
Version B (n_kinds = 5, D46): the advantage head gives one value per
(vertex, move type); Q has shape [N * 5], ordered v * 5 + type.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rl.env import MODES, N_FEATURES

N_GLOBAL = 3
MASKED = -1e9


@dataclass
class GraphBatch:
    x: torch.Tensor          # [N, F]
    orig: torch.Tensor       # [2, E] original edges (both directions)
    same: torch.Tensor       # [2, S] same-cluster links (both directions)
    batch: torch.Tensor      # [N] graph index of each vertex
    glob: torch.Tensor       # [B, N_GLOBAL]
    mask: torch.Tensor       # [N * K] bool, action has a move
    ptr: list                # vertex offsets, len B + 1
    k: int = 1               # actions per vertex (1 = Version A, 5 = Version B)

    @property
    def num_graphs(self):
        return len(self.ptr) - 1

    @property
    def aptr(self):
        """Action offsets per graph."""
        return [p * self.k for p in self.ptr]


def collate(obs_list, device="cpu") -> GraphBatch:
    """Stack observations of several graphs into one disjoint graph."""
    xs, orig, same, batch, glob, mask, ptr = [], [], [], [], [], [], [0]
    for i, o in enumerate(obs_list):
        off = ptr[-1]
        n = o["x"].shape[0]
        xs.append(o["x"])
        orig.append(o["edges"] + off)
        same.append(o["same"] + off)
        batch.append(np.full(n, i, dtype=np.int64))
        glob.append(o["glob"])
        mask.append(o["mask"])
        ptr.append(off + n)
    return GraphBatch(
        x=torch.as_tensor(np.concatenate(xs, 0), dtype=torch.float32, device=device),
        orig=torch.as_tensor(np.concatenate(orig, 1), dtype=torch.long, device=device),
        same=torch.as_tensor(np.concatenate(same, 1), dtype=torch.long, device=device),
        batch=torch.as_tensor(np.concatenate(batch), dtype=torch.long, device=device),
        glob=torch.as_tensor(np.stack(glob), dtype=torch.float32, device=device),
        mask=torch.as_tensor(np.concatenate(mask), dtype=torch.bool, device=device),
        ptr=ptr,
        k=len(obs_list[0]["mask"]) // max(1, obs_list[0]["x"].shape[0]),
    )


def _mean_neighbours(h, edges, n):
    src, dst = edges[0], edges[1]
    out = torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, dst, h[src])
    deg = torch.zeros(n, device=h.device, dtype=h.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
    return out / deg.clamp(min=1).unsqueeze(1)


def _graph_mean(values, batch, num_graphs, weight=None):
    """Per-graph mean of rows (optionally only rows with weight 1)."""
    w = torch.ones(values.shape[0], device=values.device) if weight is None else weight.float()
    if values.dim() == 1:
        s = torch.zeros(num_graphs, device=values.device).index_add_(0, batch, values * w)
    else:
        s = torch.zeros(num_graphs, values.shape[1], device=values.device).index_add_(0, batch, values * w.unsqueeze(1))
    c = torch.zeros(num_graphs, device=values.device).index_add_(0, batch, w).clamp(min=1)
    return s / (c if values.dim() == 1 else c.unsqueeze(1))


class QNet(nn.Module):
    def __init__(self, f_in=N_FEATURES, g_in=N_GLOBAL, hidden=64, rounds=2, n_kinds=1):
        super().__init__()
        self.n_kinds = n_kinds
        self.inp = nn.Linear(f_in, hidden)
        self.rounds = nn.ModuleList(
            nn.ModuleDict({"self": nn.Linear(hidden, hidden),
                           "orig": nn.Linear(hidden, hidden, bias=False),
                           "same": nn.Linear(hidden, hidden, bias=False)}) for _ in range(rounds))
        self.glob = nn.Linear(g_in, hidden)
        self.adv = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_kinds))
        self.val = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, g: GraphBatch) -> torch.Tensor:
        """Q-value per action, shape [N * K]; masked actions get a very low value."""
        n, B = g.x.shape[0], g.num_graphs
        h = F.relu(self.inp(g.x))
        for L in self.rounds:
            h = F.relu(L["self"](h) + L["orig"](_mean_neighbours(h, g.orig, n))
                       + L["same"](_mean_neighbours(h, g.same, n)))
        summary = torch.cat([_graph_mean(h, g.batch, B), F.relu(self.glob(g.glob))], dim=1)   # [B, 2h]
        adv = self.adv(torch.cat([h, summary[g.batch]], dim=1)).reshape(-1)                     # [N * K]
        val = self.val(summary).squeeze(-1)                                                       # [B]
        abatch = g.batch.repeat_interleave(self.n_kinds) if self.n_kinds > 1 else g.batch
        adv_mean = _graph_mean(adv, abatch, B, weight=g.mask)
        q = val[abatch] + adv - adv_mean[abatch]
        return q.masked_fill(~g.mask, MASKED)

    @staticmethod
    def argmax_per_graph(q, g: GraphBatch):
        """Index (within each graph) of the best action, one per graph."""
        ap = g.aptr
        return [int(torch.argmax(q[ap[i]:ap[i + 1]])) for i in range(g.num_graphs)]


def make_qnet(mode="vertex", hidden=64, rounds=2):
    f_in, k = MODES[mode]
    return QNet(f_in=f_in, hidden=hidden, rounds=rounds, n_kinds=k)
