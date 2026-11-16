"""Checkpoint M1 (decision N16): does the agent learn at all?

Trains the DQN agent on fresh tiny graphs (10-15 vertices; ER, planted, BA,
WS). Every few minutes it plays the fixed validation graphs (optimum known)
without exploration and logs the gap to the optimum next to the greedy and
random players. At the end the best checkpoint (lowest validation gap) plays
a separate test set, paired per graph against the greedy player (one run and
best of 6), the random player and GHCEVS.

Pass (N16): on the test set the learned player is far better than random and
at least as good as the greedy player (mean gap, and wins >= losses per graph).

Resumable (checkpoints/<name>/last.pt; the replay memory is not saved and is
refilled after a restart). Outputs: results/<name>_curve.csv,
results/<name>_test.csv (per graph), results/<name>_summary.csv.
Run: python3 -u -m experiments.train_m1 [--config configs/m1.json] [--minutes M] [--name N] [--fresh]
"""
import argparse
import json
import math
import shutil
import statistics as st
import time

import numpy as np
import torch

from experiments import ROOT, append_row, log
from direct_conflict_rl.dqn import Agent, NStepBuffer, Replay, play_batch
from direct_conflict_rl.env import ConflictEnv
from direct_conflict_rl.model import compact
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.reused.exact.cover_ilp import solve_cover
from direct_conflict_rl.reused.generators import make
from direct_conflict_rl.reused.heuristics.ghcevs import ghcevs


def draw(rng, v):
    """A config value: a number, or [lo, hi] -> uniform (ints: inclusive)."""
    if not isinstance(v, list):
        return v
    lo, hi = v
    if isinstance(lo, int) and isinstance(hi, int):
        return int(rng.integers(lo, hi + 1))
    return float(rng.uniform(lo, hi))


def sample_graph(rng, cfg):
    """A random training/validation/test graph that still has a conflict."""
    while True:
        spec = cfg["families"][int(rng.integers(len(cfg["families"])))]
        params = {k: draw(rng, v) for k, v in spec.items() if k != "family"}
        n = int(rng.integers(cfg["n_min"], cfg["n_max"] + 1))
        G = make(spec["family"], int(rng.integers(1 << 30)), n=n, **params).graph
        if not ConflictEnv(G).done:
            return spec["family"], G


def fixed_set(cfg, seed, count):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        fam, G = sample_graph(rng, cfg)
        out.append({"family": fam, "G": G, "opt": solve_cover(G, time_limit=120).k})
    return out


def gap(k, opt):
    return 100.0 * (k - opt) / opt


def eval_learned(agent, graphs, cfg):
    envs = play_batch(agent, [ConflictEnv(g["G"], cfg["budget_factor"]) for g in graphs])
    return [e.summary() for e in envs]


def references(graphs, cfg):
    """Greedy (1 run, best of 6 seeded runs) and random (best of 6) per graph."""
    for g in graphs:
        G, bf = g["G"], cfg["budget_factor"]
        env = ConflictEnv(G, bf)
        run_episode(env, GreedyPolicy())
        g["greedy"] = env.k
        ks = [env.k]
        for s in range(5):
            e = ConflictEnv(G, bf)
            run_episode(e, GreedyPolicy(seed=s))
            ks.append(e.k)
        g["greedy_best6"] = min(ks)
        rk = []
        for s in range(6):
            e = ConflictEnv(G, bf)
            run_episode(e, RandomPolicy(seed=s))
            rk.append(e.k)
        g["random_mean"], g["random_best6"] = st.mean(rk), min(rk)


def sign_test(wins, losses):
    """Two-sided sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "m1.json"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--eval-every", type=float, default=None, help="minutes")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--val", type=int, default=None)
    ap.add_argument("--test", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()
    cfg = json.loads(open(args.config).read())
    for key, val in (("name", args.name), ("minutes", args.minutes), ("eval_every_minutes", args.eval_every),
                     ("warmup", args.warmup), ("val_graphs", args.val), ("test_graphs", args.test)):
        if val is not None:
            cfg[key] = val
    name = cfg["name"]
    ckdir = ROOT / "checkpoints" / name
    if args.fresh and ckdir.exists():
        shutil.rmtree(ckdir)
        for suffix in ("_curve.csv", "_test.csv", "_summary.csv"):
            (ROOT / "results" / f"{name}{suffix}").unlink(missing_ok=True)
    ckdir.mkdir(parents=True, exist_ok=True)
    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(cfg.get("threads", 4))
    log(f"{name}: device={device} config={json.dumps(cfg)}")

    t0 = time.perf_counter()
    val = fixed_set(cfg, 10_000 + cfg["seed"], cfg["val_graphs"])
    references(val, cfg)
    log(f"validation set: {len(val)} graphs, optimum known ({time.perf_counter() - t0:.0f} s); "
        f"greedy gap {st.mean(gap(g['greedy'], g['opt']) for g in val):.2f}% "
        f"(best of 6: {st.mean(gap(g['greedy_best6'], g['opt']) for g in val):.2f}%), "
        f"random {st.mean(gap(g['random_mean'], g['opt']) for g in val):.1f}%")

    agent = Agent(device, cfg["hidden"], cfg["rounds"], cfg["lr"], cfg["gamma"], cfg["n_step"],
                  cfg["target_every"], cfg["grad_clip"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    elapsed, env_steps, episodes, best_gap = 0.0, 0, 0, math.inf
    if (ckdir / "last.pt").exists():
        d = torch.load(ckdir / "last.pt", map_location=device, weights_only=False)
        agent.load_state_dict(d["agent"])
        elapsed, env_steps, episodes, best_gap = d["elapsed"], d["env_steps"], d["episodes"], d["best_gap"]
        rng = np.random.default_rng(cfg["seed"] + 7919 * (1 + episodes))
        log(f"resumed at {elapsed / 60:.1f} min, {env_steps} steps, best val gap {best_gap:.2f}%")

    replay = Replay(cfg["replay"], cfg["seed"] + episodes)
    budget = cfg["minutes"] * 60
    slots = []

    def new_slot():
        _, G = sample_graph(rng, cfg)
        env = ConflictEnv(G, cfg["budget_factor"])
        return {"env": env, "obs": compact(env.observe()), "buf": NStepBuffer(cfg["n_step"], cfg["gamma"]),
                "scale": 1.0 / max(1, env.m0)}

    for _ in range(cfg["envs"]):
        slots.append(new_slot())
    recent, losses = [], []
    start = time.perf_counter() - elapsed
    next_eval = elapsed + cfg["eval_every_minutes"] * 60
    while True:
        elapsed = time.perf_counter() - start
        frac = min(1.0, elapsed / (budget * cfg["eps_frac"]))
        eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
        acts = agent.act([s["obs"] for s in slots], eps)
        for i, (s, a) in enumerate(zip(slots, acts)):
            env = s["env"]
            r, done = env.step(a)
            nxt = None if done else compact(env.observe())
            replay.add(s["buf"].push(s["obs"], a, r * s["scale"], nxt, done))
            s["obs"] = nxt
            env_steps += 1
            if done:
                episodes += 1
                recent.append(env.k * s["scale"])
                slots[i] = new_slot()
        if len(replay) >= cfg["warmup"]:
            for _ in range(cfg["learn_every"]):
                losses.append(agent.learn(replay.sample(cfg["batch_size"])))

        if elapsed >= next_eval or elapsed >= budget:
            res = eval_learned(agent, val, cfg)
            gaps = [gap(r["k"], g["opt"]) for r, g in zip(res, val)]
            vgap = st.mean(gaps)
            row = {"minutes": round(elapsed / 60, 2), "env_steps": env_steps, "episodes": episodes,
                   "learn_steps": agent.learn_steps, "eps": round(eps, 3),
                   "train_cost_per_edge": round(st.mean(recent), 3) if recent else "",
                   "loss": round(st.mean(losses), 5) if losses else "",
                   "val_gap": round(vgap, 3), "val_optimal": sum(g == 0 for g in gaps),
                   "val_truncated": sum(r["truncated"] for r in res),
                   "val_splits": round(st.mean(r["n_split"] for r in res), 2),
                   "greedy_gap": round(st.mean(gap(g["greedy"], g["opt"]) for g in val), 3),
                   "greedy_best6_gap": round(st.mean(gap(g["greedy_best6"], g["opt"]) for g in val), 3)}
            append_row(ROOT / "results" / f"{name}_curve.csv", row)
            log(f"{row['minutes']} min | steps {env_steps} eps {eps:.2f} loss {row['loss']} "
                f"train cost/m {row['train_cost_per_edge']} | VAL gap {vgap:.2f}% optimal "
                f"{row['val_optimal']}/{len(val)} trunc {row['val_truncated']} (greedy {row['greedy_gap']}%)")
            recent, losses = [], []
            state = {"agent": agent.state_dict(), "elapsed": elapsed, "env_steps": env_steps,
                     "episodes": episodes, "best_gap": min(best_gap, vgap)}
            if vgap < best_gap:
                best_gap = vgap
                torch.save(state, ckdir / "best.pt")
            torch.save(state, ckdir / "last.pt")
            next_eval += cfg["eval_every_minutes"] * 60
            if elapsed >= budget:
                break

    # ------------------------------------------------------------- final test
    log(f"training done ({env_steps} steps, {episodes} episodes); testing the best checkpoint "
        f"(val gap {best_gap:.2f}%)")
    agent.load_state_dict(torch.load(ckdir / "best.pt", map_location=device, weights_only=False)["agent"])
    test = fixed_set(cfg, 20_000 + cfg["seed"], cfg["test_graphs"])
    references(test, cfg)
    t1 = time.perf_counter()
    res = eval_learned(agent, test, cfg)
    sec = (time.perf_counter() - t1) / len(test)
    out = ROOT / "results" / f"{name}_test.csv"
    out.unlink(missing_ok=True)
    for g, r in zip(test, res):
        gh = ghcevs(g["G"])
        g["learned"], g["ghcevs"] = r["k"], gh.k
        append_row(out, {"family": g["family"], "n": g["G"].number_of_nodes(), "m": g["G"].number_of_edges(),
                         "opt": g["opt"], "learned": r["k"], "learned_splits": r["n_split"],
                         "learned_truncated": int(r["truncated"]), "greedy": g["greedy"],
                         "greedy_best6": g["greedy_best6"], "random_mean": round(g["random_mean"], 2),
                         "random_best6": g["random_best6"], "ghcevs": gh.k})

    def compare(other):
        w = sum(g["learned"] < g[other] for g in test)
        l = sum(g["learned"] > g[other] for g in test)
        return w, len(test) - w - l, l, sign_test(w, l)

    summ = {"name": name, "graphs": len(test), "learned_seconds_per_graph": round(sec, 4)}
    for key in ("learned", "greedy", "greedy_best6", "random_mean", "random_best6", "ghcevs"):
        summ[f"{key}_gap"] = round(st.mean(gap(g[key], g["opt"]) for g in test), 3)
    summ["learned_optimal"] = sum(g["learned"] == g["opt"] for g in test)
    summ["greedy_optimal"] = sum(g["greedy"] == g["opt"] for g in test)
    for other in ("greedy", "greedy_best6", "random_mean", "ghcevs"):
        w, t, l, p = compare(other)
        summ[f"vs_{other}"] = f"{w}/{t}/{l}"
        summ[f"vs_{other}_p"] = round(p, 5)
    passed = (summ["learned_gap"] < summ["random_mean_gap"] / 2
              and summ["learned_gap"] <= summ["greedy_gap"]
              and compare("greedy")[0] >= compare("greedy")[2])
    summ["M1_pass"] = passed
    (ROOT / "results" / f"{name}_summary.csv").unlink(missing_ok=True)
    append_row(ROOT / "results" / f"{name}_summary.csv", summ)
    log("TEST " + " ".join(f"{k}={v}" for k, v in summ.items()))
    log("wins/ties/losses are learned vs the other player, per graph (lower cost wins)")
    for fam in sorted({g["family"] for g in test}):
        gs = [g for g in test if g["family"] == fam]
        log(f"  {fam}: graphs={len(gs)} learned {st.mean(gap(g['learned'], g['opt']) for g in gs):.2f}% "
            f"greedy {st.mean(gap(g['greedy'], g['opt']) for g in gs):.2f}% "
            f"greedy_best6 {st.mean(gap(g['greedy_best6'], g['opt']) for g in gs):.2f}% "
            f"ghcevs {st.mean(gap(g['ghcevs'], g['opt']) for g in gs):.1f}%")
    log(f"M1 {'PASSED' if passed else 'NOT PASSED'}")


if __name__ == "__main__":
    main()
