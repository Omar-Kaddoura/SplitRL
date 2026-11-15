"""How long does one game step take? (M0 sanity check for training speed.)
Run: python3 -m experiments.env_speed [cevs|twoclub]   (twoclub: D57, start = 2CCEDVS)"""
import json
import sys
import time

from experiments.common import ROOT
from src.generators import from_config
from src.rl.env import SplitEnv
from src.rl.policies import GreedyPolicy, RandomPolicy

cfg = json.loads((ROOT / "configs/dense.json").read_text())
problem = sys.argv[1] if len(sys.argv) > 1 else "cevs"
print(f"problem {problem}")
print(f"{'graph':18s} {'n':>4s} {'steps':>6s} {'ms/step random':>15s} {'ms/step greedy':>15s} {'start k':>8s} {'best k (greedy)':>16s}")
for fam in ["er30", "planted_dense"]:
    for n in (40, 60, 100):
        G = from_config(cfg, fam, n, 0).graph
        row = []
        for pol in (RandomPolicy(0), GreedyPolicy(seed=0)):
            env = SplitEnv(G, problem=problem, seed=0)
            obs = env.reset()
            t0 = time.perf_counter()
            steps = 0
            while steps < min(env.T, 200):
                r = env.step(pol.act(obs))
                obs = r.obs
                steps += 1
            row.append((1000 * (time.perf_counter() - t0) / steps, env.initial, env.best))
        print(f"{fam:18s} {n:4d} {steps:6d} {row[0][0]:15.1f} {row[1][0]:15.1f} {row[1][1]:8d} {row[1][2]:16d}", flush=True)
