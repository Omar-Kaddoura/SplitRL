"""
N24: approximate policy iteration with greedy rollouts (a learned version of
Bertsekas' rollout algorithm).

Probe on crops of the TRAIN half of the real PACE graphs (N24 in DECISIONS.md):
trying each move of the short list (CEVSTop), finishing every try with the
deterministic in-game greedy and playing the cheapest move beats the greedy and
the randomised greedy best of 8 on every graph; the gain comes from a few moves
per game where leaving the greedy move pays off later. That search costs one
greedy game per candidate and per step (minutes to hours on real graphs), so
the network learns its answer instead:

  label   for a state s and every move a on the short list: the rollout cost
          C(s, a) = operations of a followed by the greedy to the end
  learn   Q(s, a) * m  ~  -C(s, a), differences between the moves of a state
          only (centred per state, Huber), so V(s) is free and the scale is
          operations (temperature sampling then works in operations, as N20)
  play    the move with the highest Q (one forward pass per step); playing on
          exact labels is a policy-improvement step over the greedy (never
          worse on a graph, because the greedy move is always on the list)

Round 2 (optional): states from games of the learned player, labels again by
greedy rollouts.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from direct_conflict_rl.model import seg_mean
from direct_conflict_rl.policies import BiasedGreedyPolicy, run_episode

NO_BIAS = (0.0, 0.0, 0.0)


def run_capped(env, policy, cap):
    """Play policy until the end or until the cost reaches cap; the final cost, or None if stopped."""
    while not env.done and env.k < cap:
        env.step(policy.act(env))
    return env.k if env.done else None


def rollout_costs(env, bias=NO_BIAS, extra=()) -> np.ndarray:
    """[K] for every move on env's candidate list: its cost plus the cost of the
    deterministic base player (BiasedGreedyPolicy(bias); (0, 0, 0) = the in-game
    greedy) from the state it leads to (operations from env's state).
    extra (N24 v2, parallel rollout): more base players (biases); the label is the
    cheapest finish among all of them. An extra player stops as soon as it cannot
    beat the best finish so far (so a chain of additions costs no time)."""
    c = env.candidates()
    out = np.empty(len(c), dtype=np.int64)
    for i in range(len(c)):
        e = env.clone()
        e.step(i)
        if e.done:
            out[i] = e.k - env.k
            continue
        e1 = e.clone()
        run_episode(e1, BiasedGreedyPolicy(bias))
        best = e1.k
        for b in extra:
            k2 = run_capped(e.clone(), BiasedGreedyPolicy(b), best)
            if k2 is not None and k2 < best:
                best = k2
        out[i] = best - env.k
    return out


def base_index(obs, bias=NO_BIAS):
    """Index of the deterministic base player's move in a compact observation
    (feature 0 = dconf / n0, so the score is feature 0 + bias[type])."""
    s = np.asarray(obs["feat"][:, 0], dtype=np.float64) + np.asarray(bias, dtype=np.float64)[np.asarray(obs["kind"], dtype=np.int64)]
    return int(np.flatnonzero(s == s.min())[0])


def shrink(obs):
    """A compact observation with smaller integer types (for the data files)."""
    return {"x": obs["x"], "edges": obs["edges"].astype(np.int32), "glob": obs["glob"],
            "kind": obs["kind"].astype(np.int8), "a": obs["a"].astype(np.int32),
            "b": obs["b"].astype(np.int32), "feat": obs["feat"]}


def clipped(costs, clip):
    """Rollout costs capped at (best of the state + clip): a move that sends the greedy
    into the budget rule (hundreds of forced deletions) counts as 'clip worse', so
    these rare, chaotic labels do not dominate the loss."""
    if clip is None:
        return costs
    return [np.minimum(c, c.min() + clip) for c in costs]


def centred_loss(q, g, costs, m, clip=None):
    """q: [K] Q-values of the batch g (collate of B observations); costs: B arrays of
    rollout costs; m: B edge counts. Huber loss between Q * m and -cost, both
    centred over the moves of each state."""
    dev = q.device
    costs = clipped(costs, clip)
    counts = [len(c) for c in costs]
    mm = torch.as_tensor(np.repeat(np.asarray(m, dtype=np.float32), counts), device=dev)
    y = -torch.as_tensor(np.concatenate(costs).astype(np.float32), device=dev)
    qm = q * mm
    B = g.num_graphs
    qc = qm - seg_mean(qm, g.cand_graph, B)[g.cand_graph]
    yc = y - seg_mean(y, g.cand_graph, B)[g.cand_graph]
    return F.smooth_l1_loss(qc, yc)


def listwise_loss(q, g, costs, m, tau=1.0, clip=None):
    """Cross-entropy between softmax(Q * m) over the moves of a state and the target
    softmax(-cost / tau) (tau in operations; small tau = the best moves only)."""
    dev = q.device
    costs = clipped(costs, clip)
    counts = [len(c) for c in costs]
    idx = g.cand_graph
    B = g.num_graphs
    mm = torch.as_tensor(np.repeat(np.asarray(m, dtype=np.float32), counts), device=dev)
    z = q * mm
    zmax = torch.full((B,), -torch.inf, device=dev, dtype=z.dtype).scatter_reduce(0, idx, z, reduce="amax")
    zs = z - zmax[idx].detach()
    lse = torch.log(torch.zeros(B, device=dev, dtype=z.dtype).index_add_(0, idx, torch.exp(zs)))
    logp = zs - lse[idx]
    t = []
    for c in costs:
        w = np.exp(-(c - c.min()) / tau)
        t.append(w / w.sum())
    target = torch.as_tensor(np.concatenate(t).astype(np.float32), device=dev)
    return -(target * logp).sum() / B


def choice_stats(q, g, costs, dconf_first, cap=20):
    """Per state of a batch: (regret of the network's move, regret of the greedy
    move, network move is a best move, greedy move is a best move, network move
    better than the greedy move, network move worse than the greedy move).
    Regret = its rollout cost minus the lowest rollout cost of the state, capped
    at `cap` (the rare budget-rule outliers would hide everything else).
    dconf_first: index of the greedy move per state."""
    qn = q.detach().cpu().numpy()
    out = []
    for i, c in enumerate(costs):
        z = qn[g.cand_ptr[i]:g.cand_ptr[i + 1]]
        j = int(np.argmax(z))
        gi = dconf_first[i]
        best = int(c.min())
        out.append((min(cap, int(c[j]) - best), min(cap, int(c[gi]) - best), int(c[j]) == best, int(c[gi]) == best,
                    int(c[j]) < int(c[gi]), int(c[j]) > int(c[gi])))
    return out


def greedy_index(obs_kind_dconf):
    """Index of the deterministic greedy move in a candidate list given its dconf."""
    d = np.asarray(obs_kind_dconf)
    return int(np.flatnonzero(d == d.min())[0])


@torch.no_grad()
def act(agent, obs_list, ms, temps=None, delta=0.0, bias=NO_BIAS):
    """Moves of the learned player (N24). Scores z = Q * m (operations); every move
    other than the base player's one (BiasedGreedyPolicy(bias)) pays `delta`
    operations (conservative policy improvement: leave the base move only for a
    predicted gain of more than delta). temps[i] > 0: sample ~ exp(z / temp)
    (temp in operations), else the best score, the base move on ties."""
    from direct_conflict_rl.model import collate
    g = collate(obs_list, agent.device)
    q = agent.online(g).double().cpu().numpy()
    out = []
    for i, o in enumerate(obs_list):
        z = q[g.cand_ptr[i]:g.cand_ptr[i + 1]] * ms[i] - delta
        gi = base_index(o, bias)
        z[gi] += delta
        t = temps[i] if temps is not None else 0.0
        if t > 0:
            p = np.exp((z - z.max()) / t)
            out.append(int(agent.rng.choice(len(z), p=p / p.sum())))
        else:
            out.append(gi if z[gi] >= z.max() else int(np.argmax(z)))
    return out


def play(agent, envs, temps=None, delta=0.0, bias=NO_BIAS):
    """Play envs to the end together (one network call per step). temps: one per env."""
    from direct_conflict_rl.model import compact
    temps = list(temps) if temps is not None else [0.0] * len(envs)
    while True:
        live = [i for i, e in enumerate(envs) if not e.done]
        if not live:
            return envs
        acts = act(agent, [compact(envs[i].observe()) for i in live], [envs[i].m0 for i in live],
                   [temps[i] for i in live], delta, bias)
        for i, a in zip(live, acts):
            envs[i].step(a)
