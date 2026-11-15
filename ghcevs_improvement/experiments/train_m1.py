"""Checkpoint M1 [D41]: does the RL agent learn at all?

Trains the DQN agent on fresh tiny graphs (10-15 nodes, ER and planted) and,
every few minutes, plays the 60 fixed validation graphs (optimum known from
the exact solver) with the learned player (no exploration), comparing with the
random and greedy players. Every episode starts from singletons (each vertex
alone), so there is something to learn. Pass: the learned player reaches the
optimum more often and in fewer steps than random.

Live progress goes to stdout (use nohup ... > log); resumable from
checkpoints/m1/ckpt.pt; results in results/m1_curve.csv and results/m1_summary.csv.
Run: python3 -u -m experiments.train_m1 [--minutes 30] [--fresh]
"""
import argparse
import json
import statistics as st
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from experiments.common import ROOT, append_row
from src.exact.cover_ilp import solve_cover
from src.generators import make
from src.rl.dqn import Agent, LearnedPolicy, NStepBuffer, Replay
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy, run_episode


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def sample_graph(rng, cfg):
    n = int(rng.integers(cfg["n_min"], cfg["n_max"] + 1))
    seed = int(rng.integers(1 << 30))
    if rng.random() < 0.5:
        G = make("er", seed, n=n, p=float(rng.uniform(0.3, 0.6)))
    else:
        G = make("planted", seed, n=n, smin=3, smax=6, overlap=0.2, om=2, p_del=0.1, p_add=0.1)
    return G.graph


def make_env(G, cfg, seed):
    start = [frozenset([v]) for v in G] if cfg["start"] == "singletons" else None
    return SplitEnv(G, episode_factor=cfg["episode_factor"], start_clusters=start, seed=seed)


def validation_set(cfg):
    rng = np.random.default_rng(10_000 + cfg["seed"])
    graphs = [sample_graph(rng, cfg) for _ in range(cfg["val_graphs"])]
    return graphs, [solve_cover(G).k for G in graphs]


def evaluate(policy_fn, graphs, opts, cfg):
    """Mean gap to optimum (%), share of graphs solved optimally, mean steps until the
    optimum is first reached (episode length if never)."""
    gaps, hit, steps = [], [], []
    for i, (G, opt) in enumerate(zip(graphs, opts)):
        env = make_env(G, cfg, seed=i)
        res, _, costs = run_episode(env, policy_fn(i))
        gaps.append(100 * (res["k"] - opt) / max(opt, 1))
        hit.append(res["k"] == opt)
        first = next((t for t, c in enumerate(costs) if c <= opt), env.T)
        steps.append(first)
    return st.mean(gaps), 100 * st.mean(hit), st.mean(steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_m1.json")
    p.add_argument("--minutes", type=float)
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    if a.minutes:
        cfg["minutes"] = a.minutes
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    ckdir = ROOT / "checkpoints" / "m1"
    ckdir.mkdir(parents=True, exist_ok=True)
    ckpt = ckdir / "ckpt.pt"
    curve, summary = ROOT / "results/m1_curve.csv", ROOT / "results/m1_summary.csv"

    log("building validation set (60 tiny graphs, exact optimum)...")
    vg, vopt = validation_set(cfg)
    base = {
        "random": evaluate(lambda i: RandomPolicy(seed=i), vg, vopt, cfg),
        "greedy": evaluate(lambda i: GreedyPolicy(seed=i), vg, vopt, cfg),
    }
    for k, (gap, hit, stp) in base.items():
        log(f"baseline {k:7s}: gap {gap:5.2f}% | optimum reached {hit:5.1f}% | steps to optimum {stp:5.1f}")

    agent = Agent(device=device, hidden=cfg["hidden"], rounds=cfg["rounds"], lr=cfg["lr"],
                  gamma=cfg["gamma"], n_step=cfg["n_step"], target_every=cfg["target_every"], seed=cfg["seed"])
    elapsed, env_steps = 0.0, 0
    if ckpt.exists() and not a.fresh:
        d = torch.load(ckpt, map_location=device)
        agent.load_state_dict(d["agent"])
        elapsed, env_steps = d["elapsed"], d["env_steps"]
        log(f"resumed from checkpoint: {env_steps} steps, {elapsed / 60:.1f} min already trained")
    elif a.fresh:
        for f in (curve,):
            if f.exists():
                f.unlink()

    rng = np.random.default_rng(cfg["seed"] + env_steps)
    replay = Replay(cfg["replay"], seed=cfg["seed"])
    envs, obs, bufs = [], [], []
    for i in range(cfg["envs"]):
        env = make_env(sample_graph(rng, cfg), cfg, seed=i)
        envs.append(env); obs.append(env.reset()); bufs.append(NStepBuffer(cfg["n_step"], cfg["gamma"]))

    budget = cfg["minutes"] * 60
    t_start = time.perf_counter() - elapsed
    next_eval = elapsed + cfg["eval_every_minutes"] * 60
    losses = []
    log(f"training for {cfg['minutes']:g} min with {cfg['envs']} games in parallel")
    while time.perf_counter() - t_start < budget:
        el = time.perf_counter() - t_start
        eps = cfg["eps_start"] - (cfg["eps_start"] - cfg["eps_end"]) * min(1.0, el / (cfg["eps_frac"] * budget))
        acts = agent.act(obs, eps)
        for i, env in enumerate(envs):
            r = env.step(acts[i])
            replay.add(bufs[i].push(obs[i], acts[i], r.reward, r.obs, r.done))
            obs[i] = r.obs
            if r.done:
                envs[i] = make_env(sample_graph(rng, cfg), cfg, seed=int(rng.integers(1 << 30)))
                obs[i] = envs[i].reset()
                bufs[i] = NStepBuffer(cfg["n_step"], cfg["gamma"])
        env_steps += len(envs)
        if len(replay) >= cfg["warmup"] and env_steps % cfg["learn_every"] == 0:
            losses.append(agent.learn(replay, cfg["batch_size"]))
        if el >= next_eval:
            gap, hit, stp = evaluate(lambda i: LearnedPolicy(agent), vg, vopt, cfg)
            loss = st.mean(losses[-500:]) if losses else float("nan")
            log(f"{el / 60:5.1f} min | {env_steps:8d} steps | eps {eps:.2f} | loss {loss:.4f} | "
                f"learned: gap {gap:5.2f}%, optimum {hit:5.1f}%, steps to optimum {stp:5.1f}")
            append_row(curve, dict(minutes=round(el / 60, 2), env_steps=env_steps, eps=round(eps, 3),
                                   loss=round(loss, 5), gap=round(gap, 3), optimum_pct=round(hit, 1),
                                   steps_to_opt=round(stp, 2)))
            torch.save({"agent": agent.state_dict(), "elapsed": el, "env_steps": env_steps}, ckpt)
            next_eval = el + cfg["eval_every_minutes"] * 60

    el = time.perf_counter() - t_start
    torch.save({"agent": agent.state_dict(), "elapsed": el, "env_steps": env_steps}, ckpt)
    final = evaluate(lambda i: LearnedPolicy(agent), vg, vopt, cfg)
    rows = [("random", *base["random"]), ("greedy", *base["greedy"]), ("learned", *final)]
    if summary.exists():
        summary.unlink()
    for name, gap, hit, stp in rows:
        append_row(summary, dict(player=name, gap_pct=round(gap, 3), optimum_pct=round(hit, 1),
                                 steps_to_opt=round(stp, 2), env_steps=env_steps, minutes=round(el / 60, 1)))
    log("final comparison on the 60 validation graphs (lower gap / fewer steps = better):")
    for name, gap, hit, stp in rows:
        log(f"  {name:8s} gap {gap:5.2f}% | optimum reached {hit:5.1f}% | steps to optimum {stp:5.1f}")
    ok = final[2] < base["random"][2] and final[1] >= base["random"][1]
    log(f"M1 {'PASSED' if ok else 'NOT PASSED'}: learned vs random "
        f"(steps {final[2]:.1f} vs {base['random'][2]:.1f}, optimum {final[1]:.0f}% vs {base['random'][1]:.0f}%)")


if __name__ == "__main__":
    main()
