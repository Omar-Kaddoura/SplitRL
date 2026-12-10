"""N24 data: CEVS states on crops of the training graphs, every move on the short
list (CEVSTop) labelled with its rollout cost (src/direct_conflict_rl/api.py).

Graphs: the 21 data graphs of experiments.pace.n24_split (train half only; the 6
validation graphs and the whole test half are never used here). Each game is on
a random induced subgraph of `size` vertices (uniform in [size_min, size_max],
the whole graph when it is smaller). Games: randomised base player (BiasedGreedyPolicy(--bias), random ties), with
probability `deviate` a random move of the short list instead (states off the
greedy path, as the learned player will visit). About `labels` states per game
are labelled (each needs one base-player game per move).
Output: pickled shards <out>/w<worker>_r<round>_<shard>.pkl, each a list of
(observation, rollout costs, m, (graph, vertices, step)).
Round 2 (--ckpt): the games are played by the learned player of that checkpoint
(argmax Q, or sampling with --temp), labels unchanged (greedy rollouts).
Run: python3 -u -m experiments.n24_data --minutes 60 --workers 13 --out checkpoints/n24_data
"""
import argparse
import multiprocessing
import pickle
import time
from pathlib import Path

import networkx as nx
import numpy as np

from experiments import ROOT, log
from experiments.pace import n24_split
from direct_conflict_rl.api import rollout_costs, shrink
from direct_conflict_rl.model import compact
from direct_conflict_rl.policies import BiasedGreedyPolicy
from direct_conflict_rl.problems import make_game


def crop(G, size, rng):
    n = G.number_of_nodes()
    if size >= n:
        return G
    nodes = sorted(int(v) for v in rng.choice(n, size=size, replace=False))
    return nx.convert_node_labels_to_integers(G.subgraph(nodes))


def worker(args):
    wid, a = args
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(1000 * a.seed + wid)
    data = n24_split()[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agent = None
    if a.ckpt:
        from direct_conflict_rl.dqn import Agent
        from experiments.train import load_weights
        agent = Agent("cpu", a.hidden, a.rounds, seed=wid)
        load_weights(agent, a.ckpt, "cpu")
        agent.online.eval()
    extra = (tuple(a.extra_bias),) if a.extra_bias else ()
    t_end = time.time() + 60 * a.minutes
    buf, shard, total, games = [], 0, 0, 0

    def dump():
        nonlocal buf, shard
        if buf:
            (out / f"w{wid:02d}_r{a.round}_{shard:04d}.pkl").write_bytes(pickle.dumps(buf))
            shard += 1
            buf = []

    while time.time() < t_end:
        name, _, G = data[int(rng.integers(len(data)))]
        G = crop(G, int(rng.integers(a.size_min, a.size_max + 1)), rng)
        env = make_game("cevs_top", G)
        if env.done:
            continue
        greedy = BiasedGreedyPolicy(a.bias, seed=int(rng.integers(1 << 30)))
        p = min(1.0, a.labels / max(1.0, 0.6 * env.m0))
        step = 0
        while not env.done and time.time() < t_end:
            c = env.candidates()
            if len(c) >= 2 and rng.random() < p:
                buf.append((shrink(compact(env.observe())), rollout_costs(env, a.bias, extra), env.m0,
                            (name, G.number_of_nodes(), step)))
                total += 1
                if len(buf) >= 100:
                    dump()
            if rng.random() < a.deviate:
                act = int(rng.integers(len(c)))
            elif agent is not None:
                from direct_conflict_rl.api import act as api_act
                act = api_act(agent, [compact(env.observe())], [env.m0], [a.temp], a.delta, a.bias)[0]
            else:
                act = greedy.act(env)
            env.step(act)
            step += 1
        games += 1
    dump()
    return total, games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "n24_data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--size-min", type=int, default=20)
    ap.add_argument("--size-max", type=int, default=80)
    ap.add_argument("--labels", type=float, default=25, help="labelled states per game (about)")
    ap.add_argument("--deviate", type=float, default=0.15)
    ap.add_argument("--ckpt", default=None, help="round 2: games played by this network")
    ap.add_argument("--temp", type=float, default=0.0, help="round 2: sampling temperature (operations)")
    ap.add_argument("--delta", type=float, default=0.0, help="round 2: deviation margin (api.act)")
    ap.add_argument("--bias", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="base player: penalty per type (add, del, split), conflicts per vertex (N24)")
    ap.add_argument("--extra-bias", type=float, nargs=3, default=None,
                    help="N24 v2: a second finishing player; label = cheaper finish of the two")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    log(f"n24 data: {vars(a)}")
    with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, [(w, a) for w in range(a.workers)])
    log(f"n24 data done: {sum(r[0] for r in res)} labelled states from {sum(r[1] for r in res)} games")


if __name__ == "__main__":
    main()
