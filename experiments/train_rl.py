"""Train the RL agent on dense graphs (Phase 2, M2) [D42].

Games on fresh graphs drawn from the config's train_graphs, starting from
GHCEVS's clusters. Every eval_every_minutes the learned player (no
exploration) plays 40 fixed validation graphs, and its result is compared
with the greedy player on the same graphs at the same number of steps.
A snapshot of the agent is saved at every check; the last `snapshots` ones
form the H = 10 ensemble used by experiments/eval_m2.py, and the snapshot
with the best validation score is saved as best.pt.

Live progress on stdout (use nohup ... > log); resumable from
checkpoints/<name>/ckpt.pt; curve in results/<name>_curve.csv.
Run: python3 -u -m experiments.train_rl --config configs/rl_m2.json [--minutes 180] [--fresh]
"""
import argparse
import json
import statistics as st
import time
from datetime import datetime

import numpy as np
import torch

from experiments.common import ROOT, append_row
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import Agent, LearnedPolicy, NStepBuffer, Replay
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy
from src.rl.runners import play_steps, sample_graph


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def start_of(G, cfg):
    return ghcevs(G).clusters if cfg["start"] == "ghcevs" else [frozenset([v]) for v in G]


def validation(cfg):
    rng = np.random.default_rng(50_000 + cfg["seed"])
    graphs = [sample_graph(rng, cfg["train_graphs"]) for _ in range(cfg["val_graphs"])]
    starts = [start_of(G, cfg) for G in graphs]
    return graphs, starts


def score(policy_fn, graphs, starts, cfg):
    return [play_steps(G, policy_fn(i), s, cfg["episode_factor"], seed=i)[0]
            for i, (G, s) in enumerate(zip(graphs, starts))]


def compare(ks, ref):
    """Mean % improvement over the reference (positive = better) and win/tie/loss."""
    imp = [100 * (r - k) / max(r, 1) for k, r in zip(ks, ref)]
    w = sum(k < r for k, r in zip(ks, ref)); t = sum(k == r for k, r in zip(ks, ref))
    return st.mean(imp), w, t, len(ks) - w - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_m2.json")
    p.add_argument("--minutes", type=float)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--eval-every", type=float, help="minutes between checks (default from config)")
    p.add_argument("--name", help="run name (default from config); use e.g. m2_smoke for a test run")
    p.add_argument("--eps-decay-minutes", type=float,
                   help="minutes over which exploration falls to eps_end (default eps_frac * minutes); "
                        "set it when extending a finished run, so exploration does not jump back up")
    p.add_argument("--warmup", type=int, help="steps before learning starts (default from config; lower for smoke tests)")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    if a.minutes:
        cfg["minutes"] = a.minutes
    if a.eval_every:
        cfg["eval_every_minutes"] = a.eval_every
    if a.name:
        cfg["name"] = a.name
    if a.eps_decay_minutes:
        cfg["eps_decay_minutes"] = a.eps_decay_minutes
    if a.warmup is not None:
        cfg["warmup"] = a.warmup
    name = cfg["name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    ckdir = ROOT / "checkpoints" / name
    ckdir.mkdir(parents=True, exist_ok=True)
    ckpt, curve = ckdir / "ckpt.pt", ROOT / f"results/{name}_curve.csv"

    log(f"validation set: {cfg['val_graphs']} graphs; greedy and random baselines...")
    vg, vs = validation(cfg)
    k_greedy = score(lambda i: GreedyPolicy(seed=i), vg, vs, cfg)
    k_random = score(lambda i: RandomPolicy(seed=i), vg, vs, cfg)
    imp_r, *_ = compare(k_random, k_greedy)
    log(f"baseline: random is {imp_r:+.2f}% vs greedy (negative = worse)")

    agent = Agent(device=device, hidden=cfg["hidden"], rounds=cfg["rounds"], lr=cfg["lr"],
                  gamma=cfg["gamma"], n_step=cfg["n_step"], target_every=cfg["target_every"], seed=cfg["seed"],
                  mode=cfg.get("action_mode", "vertex"))
    log(f"game version: {agent.mode} ({'agent picks vertex and move type' if agent.mode != 'vertex' else 'agent picks vertex'})")
    elapsed, env_steps, snap_id, best_val = 0.0, 0, 0, -1e9
    if ckpt.exists() and not a.fresh:
        d = torch.load(ckpt, map_location=device)
        agent.load_state_dict(d["agent"])
        elapsed, env_steps, snap_id, best_val = d["elapsed"], d["env_steps"], d["snap_id"], d["best_val"]
        log(f"resumed: {env_steps} steps, {elapsed / 60:.1f} min trained, {snap_id} snapshots")
    elif a.fresh:
        for f in [curve, *ckdir.glob("snap_*.pt"), ckdir / "best.pt"]:
            if f.exists():
                f.unlink()

    rng = np.random.default_rng(cfg["seed"] + env_steps)
    replay = Replay(cfg["replay"], seed=cfg["seed"])

    def new_env(i):
        G = sample_graph(rng, cfg["train_graphs"])
        return SplitEnv(G, episode_factor=cfg["episode_factor"], start_clusters=start_of(G, cfg),
                        seed=int(rng.integers(1 << 30)), mode=agent.mode)

    envs = [new_env(i) for i in range(cfg["envs"])]
    obs = [e.reset() for e in envs]
    bufs = [NStepBuffer(cfg["n_step"], cfg["gamma"]) for _ in envs]
    budget = cfg["minutes"] * 60
    decay = cfg.get("eps_decay_minutes", cfg["eps_frac"] * cfg["minutes"]) * 60
    t_start = time.perf_counter() - elapsed
    next_eval = elapsed + cfg["eval_every_minutes"] * 60
    losses = []
    log(f"training for {cfg['minutes']:g} min, {cfg['envs']} games in parallel")
    while time.perf_counter() - t_start < budget:
        el = time.perf_counter() - t_start
        eps = cfg["eps_start"] - (cfg["eps_start"] - cfg["eps_end"]) * min(1.0, el / decay)
        acts = agent.act(obs, eps)
        for i, env in enumerate(envs):
            r = env.step(acts[i])
            replay.add(bufs[i].push(obs[i], acts[i], r.reward, r.obs, r.done))
            obs[i] = r.obs
            if r.done:
                envs[i] = new_env(i)
                obs[i] = envs[i].reset()
                bufs[i] = NStepBuffer(cfg["n_step"], cfg["gamma"])
        env_steps += len(envs)
        if len(replay) >= cfg["warmup"]:
            losses.append(agent.learn(replay, cfg["batch_size"]))
        if el >= next_eval:
            ks = score(lambda i: LearnedPolicy(agent), vg, vs, cfg)
            imp, w, t, l = compare(ks, k_greedy)
            loss = st.mean(losses[-500:]) if losses else float("nan")
            loss_txt = f"loss {loss:.4f}" if losses else f"warm-up {len(replay)}/{cfg['warmup']}, not learning yet"
            took = time.perf_counter() - t_start - el
            log(f"{el / 60:6.1f} min | {env_steps:9d} steps | eps {eps:.2f} | {loss_txt} | "
                f"learned vs greedy: {imp:+.2f}% (wins {w}, ties {t}, losses {l}) [check took {took:.0f}s]")
            append_row(curve, dict(minutes=round(el / 60, 2), env_steps=env_steps, eps=round(eps, 3),
                                   loss=round(loss, 5), improvement_vs_greedy_pct=round(imp, 3),
                                   wins=w, ties=t, losses=l))
            torch.save(agent.online.state_dict(), ckdir / f"snap_{snap_id:03d}.pt")
            old = sorted(ckdir.glob("snap_*.pt"))[:-cfg["snapshots"]]
            for f in old:
                f.unlink()
            snap_id += 1
            if imp > best_val:
                best_val = imp
                torch.save(agent.online.state_dict(), ckdir / "best.pt")
            torch.save({"agent": agent.state_dict(), "elapsed": el, "env_steps": env_steps,
                        "snap_id": snap_id, "best_val": best_val}, ckpt)
            # count from the END of the check, so a slow check cannot leave no time to train
            next_eval = time.perf_counter() - t_start + cfg["eval_every_minutes"] * 60

    el = time.perf_counter() - t_start
    torch.save({"agent": agent.state_dict(), "elapsed": el, "env_steps": env_steps,
                "snap_id": snap_id, "best_val": best_val}, ckpt)
    log(f"done: {env_steps} steps in {el / 60:.1f} min; best validation {best_val:+.2f}% vs greedy; "
        f"{len(list(ckdir.glob('snap_*.pt')))} snapshots in {ckdir}")


if __name__ == "__main__":
    main()
