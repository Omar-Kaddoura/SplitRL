"""
N-step dueling double DQN for the vertex-splitting game (Phase 2, M1) [D41].

- Replay memory of n-step transitions (obs, action, R, next_obs, done, gamma^k).
- Double DQN target: the online net picks the next vertex, the target net
  scores it (van Hasselt et al. 2016); dueling head in QNet.
- Huber loss, AdamW, gradient clipping, hard target update every
  `target_every` learning steps.
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from src.rl.model import MASKED, QNet, collate, make_qnet


class NStepBuffer:
    """Per-environment helper that turns 1-step transitions into n-step ones."""

    def __init__(self, n, gamma):
        self.n, self.gamma = n, gamma
        self.q = deque()

    def push(self, obs, action, reward, next_obs, done):
        """Add one step; return the list of finished n-step transitions."""
        self.q.append((obs, action, reward))
        out = []
        if len(self.q) >= self.n:
            out.append(self._make(next_obs, done))
            self.q.popleft()
        if done:                                      # flush the remaining tail
            while self.q:
                out.append(self._make(next_obs, True))
                self.q.popleft()
        return out

    def _make(self, next_obs, done):
        R, g = 0.0, 1.0
        for _, _, r in self.q:
            R += g * r
            g *= self.gamma
        obs, action, _ = self.q[0]
        return (obs, action, R, next_obs, float(done), g)


class Replay:
    def __init__(self, capacity, seed=0):
        self.data = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, transitions):
        self.data.extend(transitions)

    def sample(self, k):
        return self.rng.sample(self.data, k)

    def __len__(self):
        return len(self.data)


class Agent:
    def __init__(self, device="cpu", hidden=64, rounds=2, lr=3e-4, gamma=0.95, n_step=3,
                 target_every=1000, grad_clip=10.0, seed=0, mode="vertex"):
        torch.manual_seed(seed)
        self.device, self.mode = device, mode
        self.online = make_qnet(mode, hidden, rounds).to(device)
        self.target = make_qnet(mode, hidden, rounds).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.AdamW(self.online.parameters(), lr=lr)
        self.gamma, self.n_step = gamma, n_step
        self.target_every, self.grad_clip = target_every, grad_clip
        self.learn_steps = 0
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, obs_list, eps):
        """One action per graph: random (prob eps) among actions with a move, else argmax Q."""
        g = collate(obs_list, self.device)
        q = self.online(g)
        best = QNet.argmax_per_graph(q, g)
        acts = []
        for o, b in zip(obs_list, best):
            if self.rng.random() < eps:
                idx = np.flatnonzero(o["mask"])
                acts.append(int(self.rng.choice(idx)) if len(idx) else 0)
            else:
                acts.append(b)
        return acts

    @torch.no_grad()
    def rank(self, obs, k):
        """Up to k actions of one graph with a move, best Q first (for reuse > 1, D54)."""
        g = collate([obs], self.device)
        q = self.online(g)
        top = torch.topk(q, min(k, q.shape[0]))
        return [int(a) for a, v in zip(top.indices.tolist(), top.values.tolist()) if v > MASKED / 2]

    def learn(self, replay: Replay, batch_size):
        batch = replay.sample(batch_size)
        obs, acts, R, nxt, done, gam = zip(*batch)
        g = collate(list(obs), self.device)
        q = self.online(g)
        idx = torch.as_tensor([g.aptr[i] + a for i, a in enumerate(acts)], device=self.device)
        q_sa = q[idx]
        with torch.no_grad():
            g2 = collate(list(nxt), self.device)
            a2 = QNet.argmax_per_graph(self.online(g2), g2)                      # online picks
            idx2 = torch.as_tensor([g2.aptr[i] + a for i, a in enumerate(a2)], device=self.device)
            q_next = self.target(g2)[idx2]                                       # target scores
            has_move = g2.mask[idx2]
            q_next = torch.where(has_move, q_next, torch.zeros_like(q_next))
            target = (torch.as_tensor(R, dtype=torch.float32, device=self.device)
                      + torch.as_tensor(gam, dtype=torch.float32, device=self.device)
                      * (1 - torch.as_tensor(done, dtype=torch.float32, device=self.device)) * q_next)
        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        # Report the loss over actions that had a move only [D61]: a stuck state
        # (no vertex has a move) stores an action whose Q is MASKED = -1e9; it
        # gives no gradient but adds ~1.6e7 to the batch mean.
        valid = g.mask[idx]
        with torch.no_grad():
            return F.smooth_l1_loss(q_sa[valid], target[valid]).item() if valid.any() else 0.0

    # -- checkpoints ------------------------------------------------------------
    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "opt": self.opt.state_dict(), "learn_steps": self.learn_steps}

    def load_state_dict(self, d):
        self.online.load_state_dict(d["online"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["opt"])
        self.learn_steps = d["learn_steps"]


class LearnedPolicy:
    """Greedy (eps = 0) player using a trained agent, for evaluation with run_episode.
    reuse = k > 1 (D54): one network call ranks the actions; the next k - 1 steps
    take the next-ranked actions that still have a move, without a new call.
    reuse = 1 is the original player."""

    def __init__(self, agent, eps=0.0, reuse=1):
        self.agent, self.eps, self.reuse = agent, eps, reuse
        self.mode = agent.mode
        self.queue = []

    def act(self, obs):
        if self.reuse <= 1:
            return self.agent.act([obs], self.eps)[0]
        if self.eps > 0 and self.agent.rng.random() < self.eps:
            idx = np.flatnonzero(obs["mask"])
            return int(self.agent.rng.choice(idx)) if len(idx) else 0
        while self.queue:
            a = self.queue.pop(0)
            if obs["mask"][a]:
                return a
        ranked = self.agent.rank(obs, self.reuse)
        if not ranked:
            return 0
        self.queue = ranked[1:]
        return ranked[0]
