"""
N-step double DQN for the direct conflict game (checkpoint M1, decision N16).

- Reward per step = -1 / m (m = original edges; forced deletions at the budget
  are charged the same way), gamma = 1: the return is minus the cost of the
  solution divided by m. The scaling keeps targets of graphs of different
  sizes in a similar range and does not change which solution is best.
- n-step transitions (obs, action, R, next_obs, done, discount).
- Double DQN target: the online net picks the next operation, the target
  net scores it. Huber loss, AdamW, gradient clipping, hard target update.
- Exploration (epsilon): pick an operation type at random, then a candidate
  of that type at random (as RandomPolicy), so types with few candidates
  (deletes) are not drowned by types with many (adds).
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from direct_conflict_rl.model import QNet, collate, compact, seg_argmax


class NStepBuffer:
    """Per-environment helper that turns 1-step transitions into n-step ones."""

    def __init__(self, n, gamma):
        self.n, self.gamma = n, gamma
        self.q = deque()

    def push(self, obs, action, reward, next_obs, done):
        """Add one step; return the finished n-step transitions."""
        self.q.append((obs, action, reward))
        out = []
        if len(self.q) >= self.n:
            out.append(self._make(next_obs, done))
            self.q.popleft()
        if done:
            while self.q:
                out.append(self._make(None, True))
                self.q.popleft()
        return out

    def _make(self, next_obs, done):
        R, g = 0.0, 1.0
        for _, _, r in self.q:
            R += g * r
            g *= self.gamma
        obs, action, _ = self.q[0]
        return (obs, action, R, None if done else next_obs, float(done), g)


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


def random_action(obs, rng):
    kinds = np.unique(obs["kind"])
    kind = rng.choice(kinds)
    return int(rng.choice(np.flatnonzero(obs["kind"] == kind)))


class Agent:
    def __init__(self, device="cpu", hidden=64, rounds=3, lr=3e-4, gamma=1.0, n_step=3,
                 target_every=1000, grad_clip=10.0, seed=0):
        torch.manual_seed(seed)
        self.device = device
        self.online = QNet(hidden, rounds).to(device)
        self.target = QNet(hidden, rounds).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.AdamW(self.online.parameters(), lr=lr)
        self.gamma, self.n_step = gamma, n_step
        self.target_every, self.grad_clip = target_every, grad_clip
        self.learn_steps = 0
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, obs_list, eps=0.0, temps=None):
        """One candidate index per observation: random (prob eps), else the best Q.
        temps (test-time sampling, N20): one temperature per observation in Q
        units; > 0 samples a candidate with probability ~ exp(Q / temp)."""
        g = collate(obs_list, self.device)
        q = self.online(g)
        best = seg_argmax(q, g.cand_graph, g.num_graphs).tolist()
        if temps is not None:
            qn = q.double().cpu().numpy()
        acts = []
        for i, o in enumerate(obs_list):
            if temps is not None and temps[i] > 0:
                z = qn[g.cand_ptr[i]:g.cand_ptr[i + 1]]
                p = np.exp((z - z.max()) / temps[i])
                acts.append(int(self.rng.choice(len(z), p=p / p.sum())))
            elif eps > 0 and self.rng.random() < eps:
                acts.append(random_action(o, self.rng))
            else:
                acts.append(best[i] - g.cand_ptr[i])
        return acts

    def learn(self, batch):
        obs, acts, R, nxt, done, disc = zip(*batch)
        g = collate(list(obs), self.device)
        q = self.online(g)
        q_sa = q[torch.as_tensor([g.cand_ptr[i] + a for i, a in enumerate(acts)], device=self.device)]
        R = torch.as_tensor(R, dtype=torch.float32, device=self.device)
        target = R.clone()
        live = [i for i, d in enumerate(done) if not d]
        if live:
            with torch.no_grad():
                g2 = collate([nxt[i] for i in live], self.device)
                a2 = seg_argmax(self.online(g2), g2.cand_graph, g2.num_graphs)    # online picks
                q2 = self.target(g2)[a2]                                          # target scores
                d = torch.as_tensor([disc[i] for i in live], dtype=torch.float32, device=self.device)
                target[torch.as_tensor(live, device=self.device)] += d * q2
        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "opt": self.opt.state_dict(), "learn_steps": self.learn_steps}

    def load_state_dict(self, d):
        self.online.load_state_dict(d["online"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["opt"])
        self.learn_steps = d["learn_steps"]


def play_batch(agent, envs, eps=0.0, temp=0.0):
    """Play all envs to the end together (one network call per step for all
    unfinished envs). Returns the envs. temp > 0 (test-time sampling, N20):
    sample moves with probability ~ exp(Q / (temp / m)), i.e. temp is in units
    of operations (Q = -(remaining cost) / m), the same for every graph size."""
    while True:
        live = [e for e in envs if not e.done]
        if not live:
            return envs
        temps = [temp / max(1, e.m0) for e in live] if temp > 0 else None
        acts = agent.act([compact(e.observe()) for e in live], eps, temps)
        for e, a in zip(live, acts):
            e.step(a)
