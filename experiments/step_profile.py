"""Step 3: where does the time of one game step go? [D54]

One game of 2n steps from GHCEVS per player, on fresh synthetic graphs
(ER 30%/50%, BA, WS; n = 50, 100; seeds 900+; no PACE test/reserve graphs).
Game time per step is split into: all vertex moves (vertex_moves for every
vertex), features (the rest of building the observation) and the rest of
the step (applying the move). Player time per step: for the learned player
with reuse = 1, building the batch, forward pass and argmax (GPU synchronised
after each part); for the others only the total.
Players: greedy; learned on cuda (the current setting); learned on cpu with
1 and 4 threads; learned on cuda with reuse = 2, 4, 8.
Output: results/step_profile.csv and a table on stdout (ms per step, steps
per second relative to greedy on the same graph, k after the game).
Run alone on the PC: python3 -u -m experiments.step_profile [--agent configs/rl_pace_wide.json:pace_wide_s0]
"""
import argparse
import json
import time
from collections import defaultdict

import torch

from experiments.common import ROOT, append_row
from experiments.eval_m2 import load_agent
from src.exact.ilp import _clean, cevs_cost
from src.generators import make
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import LearnedPolicy
from src.rl.env import SplitEnv
from src.rl.model import QNet, collate
from src.rl.policies import GreedyPolicy

GRAPHS = [("er", {"p": 0.3, "connected": True}), ("er", {"p": 0.5, "connected": True}),
          ("ba", {"m": 8}), ("ws", {"k": 12, "p": 0.2})]
SIZES = [50, 100]
SEEDS = [900, 901]
perf = time.perf_counter


def timed(fn, tm, key):
    def wrap(*a, **k):
        t = perf()
        out = fn(*a, **k)
        tm[key] += perf() - t
        return out
    return wrap


class BreakdownPlayer:
    """Same choice as LearnedPolicy(agent) (eps = 0, reuse = 1), with timers."""
    mode = "vertex"

    def __init__(self, agent, tm):
        self.agent, self.tm = agent, tm
        self.sync = torch.cuda.synchronize if str(agent.device).startswith("cuda") else (lambda: None)

    @torch.no_grad()
    def act(self, obs):
        t = perf(); g = collate([obs], self.agent.device); self.sync(); t1 = perf()
        q = self.agent.online(g); self.sync(); t2 = perf()
        a = QNet.argmax_per_graph(q, g)[0]; t3 = perf()
        self.tm["collate"] += t1 - t; self.tm["forward"] += t2 - t1; self.tm["argmax"] += t3 - t2
        return a


def play(G, player, start, tm):
    """One game of 2n steps; returns k of the cleaned best family. Fills tm (seconds)."""
    env = SplitEnv(G, episode_factor=2.0, start_clusters=start, seed=0)
    from src.rl import env as env_mod
    orig_vm = env_mod.vertex_moves
    env_mod.vertex_moves = timed(orig_vm, tm, "moves")         # counts every vertex_moves call
    env._obs = timed(env._obs, tm, "obs")
    try:
        obs, done = env.reset(), False
        tm.clear()                                              # time the steps only
        while not done:
            t = perf(); a = player.act(obs); tm["player"] += perf() - t
            t = perf(); r = env.step(a); tm["step"] += perf() - t
            obs, done = r.obs, r.done
    finally:
        env_mod.vertex_moves = orig_vm
    return cevs_cost(G, _clean(env.best_family)), env.t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="configs/rl_pace_wide.json:pace_wide_s0")
    p.add_argument("--out", default="step_profile")
    a = p.parse_args()
    path, _, run = a.agent.partition(":")
    cfg = json.loads((ROOT / path).read_text())
    ck = ROOT / "checkpoints" / (run or cfg["name"]) / "best.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu, cpu = load_agent(ck, dev, cfg), load_agent(ck, "cpu", cfg)
    default_threads = torch.get_num_threads()
    out = ROOT / f"results/{a.out}.csv"
    if out.exists():
        out.unlink()
    players = [("greedy", None, lambda tm: GreedyPolicy(seed=0)),
               (f"learned_{dev}", None, lambda tm: BreakdownPlayer(gpu, tm)),
               ("learned_cpu_1thread", 1, lambda tm: BreakdownPlayer(cpu, tm)),
               ("learned_cpu_4threads", 4, lambda tm: BreakdownPlayer(cpu, tm))] + \
              [(f"learned_{dev}_reuse{k}", None, lambda tm, k=k: LearnedPolicy(gpu, reuse=k)) for k in (2, 4, 8)]
    print(f"device {dev}, agent {ck.relative_to(ROOT)}, torch threads {default_threads}")
    print(f"{'graph':16s} {'n':>4s} {'player':24s} {'ms/step':>8s} {'game':>6s} {'moves':>6s} {'feat':>6s} "
          f"{'player':>7s} {'collate':>7s} {'fwd':>6s} {'argmax':>6s} {'speed':>6s} {'k':>6s}", flush=True)
    for gen, params in GRAPHS:
        for n in SIZES:
            for seed in SEEDS:
                G = make(gen, seed, n=n, **params).graph
                start = ghcevs(G).clusters
                name = f"{gen}" + (f"{int(100 * params['p'])}" if gen == "er" else "")
                base = None
                for pname, threads, mk in players:
                    torch.set_num_threads(threads or default_threads)
                    tm = defaultdict(float)
                    player = mk(tm)
                    if str(getattr(getattr(player, "agent", None), "device", "")).startswith("cuda"):
                        play(G, player, start, defaultdict(float))       # warm-up game (CUDA kernels)
                        tm, player = defaultdict(float), None
                        player = mk(tm)                                  # fresh player (empty reuse queue)
                    k, steps = play(G, player, start, tm)
                    ms = lambda key: 1000 * tm[key] / steps
                    total = ms("step") + ms("player")
                    base = base or total
                    row = dict(graph=name, n=n, seed=seed, player=pname, steps=steps,
                               ms_step=round(total, 3), ms_game=round(ms("step"), 3),
                               ms_moves=round(ms("moves"), 3), ms_features=round(ms("obs") - ms("moves"), 3),
                               ms_player=round(ms("player"), 3), ms_collate=round(ms("collate"), 3),
                               ms_forward=round(ms("forward"), 3), ms_argmax=round(ms("argmax"), 3),
                               speed_vs_greedy=round(base / total, 3), k=k, m=G.number_of_edges())
                    append_row(out, row)
                    print(f"{name:16s} {n:4d} {pname:24s} {row['ms_step']:8.2f} {row['ms_game']:6.2f} "
                          f"{row['ms_moves']:6.2f} {row['ms_features']:6.2f} {row['ms_player']:7.2f} "
                          f"{row['ms_collate']:7.2f} {row['ms_forward']:6.2f} {row['ms_argmax']:6.2f} "
                          f"{row['speed_vs_greedy']:6.2f} {k:6d}", flush=True)
    torch.set_num_threads(default_threads)
    print(f"written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
