"""Train and test the DQN agent of the vertex-splitting game (M1 = N16, M2 = N17;
any problem plug-in by the config key "problem": cevs / splitonly / twoclub, N18).

Trains on fresh random graphs drawn from the config. Every few minutes it plays
the fixed validation graphs without exploration and logs the gap to the
reference cost next to the greedy player. At the end the best checkpoint
(lowest validation gap) plays a separate test set, paired per graph against the
greedy player (one run and best of 6), the random player and the problem's
baseline heuristic (GHCEVS / greedy clique cover / 2CCEDVS).

Reference cost per graph (N17): the exact optimum when the ILP proves it within
`exact_seconds`; otherwise the best cost known (ILP incumbent, every player on
that graph, the learned one included on the test set). With every optimum
proven (M1) this is just the optimum. Gaps on the proven subset are reported
separately. The pass tests compare costs per graph and do not need the optimum.

Starting point (N17): random weights (default), or `--init-from CKPT` = the
network weights of an earlier checkpoint (fresh optimizer, fresh replay; the
rest of training identical). `--test-only CKPT` skips training and tests that
checkpoint as it is (zero-shot transfer).

The validation and test sets (graphs + ILP results) are cached under
checkpoints/sets/, so every run with the same graph config uses the same graphs
and the ILP runs once.

M3 (N19): the M2 rule, at 50-100 vertices (fine-tuned) and 100-200 (zero-shot).
N20: also `beats_baseline` (wins > losses vs the baseline heuristic, p < 0.05);
config "samples" = k adds the best of the greedy run and k runs that sample
moves ~ exp(Q / (sample_temp / m)) ("learned_best"), and for split-only the
randomised clique cover given the same time per graph ("baseline_rnd").

Pass rules: M1 (N16) learned gap < half of random's, <= greedy's, wins >= losses
vs greedy. M2 (N17) learned gap <= greedy's, wins > losses vs greedy, sign test
p < 0.05.

Resumable (checkpoints/<name>/last.pt; the replay memory is not saved and is
refilled after a restart). Outputs: results/<name>_curve.csv,
results/<name>_test.csv (per graph), results/<name>_summary.csv.
Run: python3 -u -m experiments.train [--config configs/m1.json] [--minutes M] [--name N] [--fresh]
         [--init-from CKPT | --test-only CKPT]
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import pickle
import shutil
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from experiments import ROOT, append_row, log
from direct_conflict_rl.dqn import Agent, NStepBuffer, Replay, play_batch
from direct_conflict_rl.model import compact
from direct_conflict_rl.policies import GreedyPolicy, RandomPolicy, run_episode
from direct_conflict_rl.reused.generators import make
from direct_conflict_rl.problems import BASELINE_NAME, base_problem, baseline, make_game
from direct_conflict_rl.problems import exact as exact_solve


def draw(rng, v):
    """A config value: a number, or [lo, hi] -> uniform (ints: inclusive)."""
    if not isinstance(v, list):
        return v
    lo, hi = v
    if isinstance(lo, int) and isinstance(hi, int):
        return int(rng.integers(lo, hi + 1))
    return float(rng.uniform(lo, hi))


_PACE = {}


def pace_sample(rng, spec):
    """N23: a PACE graph of the split (experiments/pace.py), as a random induced
    subgraph keeping a fraction `sub` = [lo, hi] of its vertices (1.0 = whole graph)."""
    import networkx as nx
    key = (spec.get("nmin", 20), spec.get("nmax", 120), spec.get("split", "train"))
    if key not in _PACE:
        from experiments.pace import pace_graphs
        _PACE[key] = [G for _, _, G in pace_graphs(*key)]
    graphs = _PACE[key]
    G = graphs[int(rng.integers(len(graphs)))]
    lo, hi = spec.get("sub", [1.0, 1.0])
    keep = draw(rng, [float(lo), float(hi)])
    n = G.number_of_nodes()
    k = max(10, int(round(keep * n)))
    if k < n:
        nodes = sorted(int(v) for v in rng.choice(n, size=k, replace=False))
        G = nx.convert_node_labels_to_integers(G.subgraph(nodes))
    return G


def sample_graph(rng, cfg):
    """A random training/validation/test graph that still has a conflict."""
    while True:
        spec = cfg["families"][int(rng.integers(len(cfg["families"])))]
        if spec["family"] == "pace":
            G = pace_sample(rng, spec)
        else:
            params = {k: draw(rng, v) for k, v in spec.items() if k != "family"}
            n = int(rng.integers(cfg["n_min"], cfg["n_max"] + 1))
            G = make(spec["family"], int(rng.integers(1 << 30)), n=n, **params).graph
        if not make_game(cfg.get("problem", "cevs"), G).done:
            return spec["family"], G


def exact(args):
    """Exact method of the problem on one graph: (k or None, proven, seconds)."""
    G, seconds, max_cand, problem = args
    t0 = time.perf_counter()
    k, proven = exact_solve(problem, G, seconds, max_cand)     # (None, False) if no exact method / not solved
    return k, proven, round(time.perf_counter() - t0, 1)


def fixed_set(cfg, seed, count):
    """Fixed graphs + ILP result, cached on disk (same graph config -> same graphs)."""
    problem = cfg.get("problem", "cevs")
    key = json.dumps({k: cfg.get(k) for k in ("n_min", "n_max", "families", "exact_seconds",
                                              "exact_max_candidates")} | {"seed": seed, "count": count}
                     | ({"problem": problem} if problem != "cevs" else {}),        # CEVS keys unchanged (M2 cache)
                     sort_keys=True)
    path = ROOT / "checkpoints" / "sets" / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    rng = np.random.default_rng(seed)
    out = [dict(zip(("family", "G"), sample_graph(rng, cfg))) for _ in range(count)]
    jobs = [(g["G"], cfg.get("exact_seconds", 120), cfg.get("exact_max_candidates"), problem) for g in out]
    workers = cfg.get("set_workers", 1)
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:  # CUDA may be up
            res = list(ex.map(exact, jobs))
    else:
        res = [exact(j) for j in jobs]
    for g, (k, proven, sec) in zip(out, res):
        g["ilp"], g["proven"], g["ilp_seconds"] = k, proven, sec
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def set_reference(g, keys):
    """g['opt'] = proven optimum, else the best cost known among the ILP incumbent and g[keys]."""
    if g["proven"]:
        g["opt"] = g["ilp"]
    else:
        g["opt"] = min([g[k] for k in keys] + ([g["ilp"]] if g["ilp"] is not None else []))


def game(cfg, G):
    """A new game of the configured problem (plug-in) on G."""
    return make_game(cfg.get("problem", "cevs"), G, cfg["budget_factor"])


def gap(k, opt):
    return 100.0 * (k - opt) / opt


def eval_learned(agent, graphs, cfg):
    envs = play_batch(agent, [game(cfg, g["G"]) for g in graphs])
    return [e.summary() for e in envs]


def references(graphs, cfg):
    """Greedy (1 run, best of R seeded runs) and random (best of R) per graph, and
    the problem's baseline. R = cfg "reference_runs" (6; M3 uses fewer because
    games on 50-200 vertices are long). The keys keep the name *_best6."""
    R = cfg.get("reference_runs", 6)
    for g in graphs:
        G = g["G"]
        t0 = time.perf_counter()
        g["baseline"] = baseline(cfg.get("problem", "cevs"), G)
        g["baseline_seconds"] = time.perf_counter() - t0
        env = game(cfg, G)
        run_episode(env, GreedyPolicy())
        g["greedy"] = env.k
        ks = [env.k]
        for s in range(R - 1):
            e = game(cfg, G)
            run_episode(e, GreedyPolicy(seed=s))
            ks.append(e.k)
        g["greedy_best6"] = min(ks)
        rk = []
        for s in range(R):
            e = game(cfg, G)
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


def load_weights(agent, path, device):
    """Network weights only (online + target) from a checkpoint; optimizer and step count stay fresh."""
    d = torch.load(path, map_location=device, weights_only=False)["agent"]
    agent.online.load_state_dict(d["online"])
    agent.target.load_state_dict(d["online"])


def train(cfg, agent, val, ckdir, device):
    """The training loop; returns the best validation gap. Resumes from ckdir/last.pt."""
    name = cfg["name"]
    rng = np.random.default_rng(cfg["seed"])
    elapsed, env_steps, episodes, best_gap = 0.0, 0, 0, math.inf
    if (ckdir / "last.pt").exists():
        d = torch.load(ckdir / "last.pt", map_location=device, weights_only=False)
        agent.load_state_dict(d["agent"])
        elapsed, env_steps, episodes, best_gap = d["elapsed"], d["env_steps"], d["episodes"], d["best_gap"]
        rng = np.random.default_rng(cfg["seed"] + 7919 * (1 + episodes))
        log(f"resumed at {elapsed / 60:.1f} min, {env_steps} steps, best val gap {best_gap:.2f}%")
    elif cfg.get("init_from"):
        load_weights(agent, cfg["init_from"], device)
        log(f"start: network weights from {cfg['init_from']} (fresh optimizer and replay)")
    else:
        log("start: random weights")

    replay = Replay(cfg["replay"], cfg["seed"] + episodes)
    budget = cfg["minutes"] * 60
    slots = []

    def new_slot():
        _, G = sample_graph(rng, cfg)
        env = game(cfg, G)
        return {"env": env, "obs": compact(env.observe()), "buf": NStepBuffer(cfg["n_step"], cfg["gamma"]),
                "scale": 1.0 / max(1, env.m0)}

    for _ in range(cfg["envs"]):
        slots.append(new_slot())
    recent, losses = [], []
    start = time.perf_counter() - elapsed
    next_eval = elapsed + cfg["eval_every_minutes"] * 60
    if elapsed == 0.0:                       # minute-0 point of the curve (matters for a warm start)
        next_eval = 0.0
    while True:
        elapsed = time.perf_counter() - start
        frac = min(1.0, elapsed / (budget * cfg["eps_frac"]))
        eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
        if elapsed >= next_eval or elapsed >= budget:
            res = eval_learned(agent, val, cfg)
            gaps = [gap(r["k"], g["opt"]) for r, g in zip(res, val)]
            vgap = st.mean(gaps)
            row = {"minutes": round(elapsed / 60, 2), "env_steps": env_steps, "episodes": episodes,
                   "learn_steps": agent.learn_steps, "eps": round(eps, 3),
                   "train_cost_per_edge": round(st.mean(recent), 3) if recent else "",
                   "loss": round(st.mean(losses), 5) if losses else "",
                   "val_gap": round(vgap, 3), "val_optimal": sum(g <= 0 for g in gaps),
                   "val_truncated": sum(r["truncated"] for r in res),
                   "val_splits": round(st.mean(r["n_split"] for r in res), 2),
                   "greedy_gap": round(st.mean(gap(g["greedy"], g["opt"]) for g in val), 3),
                   "greedy_best6_gap": round(st.mean(gap(g["greedy_best6"], g["opt"]) for g in val), 3)}
            append_row(ROOT / "results" / f"{name}_curve.csv", row)
            log(f"{row['minutes']} min | steps {env_steps} eps {eps:.2f} loss {row['loss']} "
                f"train cost/m {row['train_cost_per_edge']} | VAL gap {vgap:.2f}% at-reference "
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
            start += time.perf_counter() - start - elapsed    # evaluation time is not training time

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
    log(f"training done ({env_steps} steps, {episodes} episodes); best val gap {best_gap:.2f}%")
    return best_gap


def test(cfg, agent, origin):
    """Play the test set with the loaded agent; write <name>_test.csv and _summary.csv."""
    name, milestone = cfg["name"], cfg.get("milestone", "M1")
    test = fixed_set(cfg, 20_000 + cfg["seed"], cfg["test_graphs"])
    references(test, cfg)
    t1 = time.perf_counter()
    res = eval_learned(agent, test, cfg)
    sec = (time.perf_counter() - t1) / len(test)
    for g, r in zip(test, res):
        g["learned"], g["learned_splits"], g["learned_truncated"] = r["k"], r["n_split"], int(r["truncated"])
    keys = ["learned", "greedy", "greedy_best6", "random_best6", "baseline"]
    # N20: best of the greedy run and `samples` runs that sample moves ~ exp(Q / (temp/m))
    samples = cfg.get("samples", 0)
    sec_best = sec
    if samples:
        t2 = time.perf_counter()
        for g in test:
            g["learned_best"] = g["learned"]
        for s in range(samples):
            agent.rng = np.random.default_rng(1000 + s)
            envs = play_batch(agent, [game(cfg, g["G"]) for g in test], temp=cfg.get("sample_temp", 0.5))
            for g, e in zip(test, envs):
                g["learned_best"] = min(g["learned_best"], e.k)
        sec_best = sec + (time.perf_counter() - t2) / len(test)
        keys.append("learned_best")
        log(f"best of 1 + {samples} sampled runs: {sec_best:.2f} s per graph")
        # split-only: the clique cover has a randomised version; give it the same time
        if base_problem(cfg.get("problem", "cevs")) == "splitonly":
            from direct_conflict_rl.reused.heuristics.clique_cover import best_of_n
            budget = min(sec_best, cfg.get("baseline_rnd_cap", 30.0))
            for i, g in enumerate(test):
                g["baseline_rnd"] = best_of_n(g["G"], budget, seed=i)[0]
            keys.append("baseline_rnd")
            log(f"randomised clique cover, best within {budget:.2f} s per graph")
    for g in test:
        set_reference(g, tuple(keys))
    out = ROOT / "results" / f"{name}_test.csv"
    out.unlink(missing_ok=True)
    for g in test:
        append_row(out, {"family": g["family"], "n": g["G"].number_of_nodes(), "m": g["G"].number_of_edges(),
                         "ref": g["opt"], "proven": int(g["proven"]), "ilp": "" if g["ilp"] is None else g["ilp"],
                         "learned": g["learned"], "learned_splits": g["learned_splits"],
                         "learned_truncated": g["learned_truncated"], "greedy": g["greedy"],
                         "greedy_best6": g["greedy_best6"], "random_mean": round(g["random_mean"], 2),
                         "random_best6": g["random_best6"], "baseline": g["baseline"],
                         "learned_best": g.get("learned_best", ""), "baseline_rnd": g.get("baseline_rnd", "")})

    def compare(other, mine="learned"):
        w = sum(g[mine] < g[other] for g in test)
        l = sum(g[mine] > g[other] for g in test)
        return w, len(test) - w - l, l, sign_test(w, l)

    proven = [g for g in test if g["proven"]]
    summ = {"name": name, "problem": cfg.get("problem", "cevs"),
            "baseline": BASELINE_NAME[cfg.get("problem", "cevs")], "start": origin,
            "graphs": len(test), "proven_optimal": len(proven),
            "learned_seconds_per_graph": round(sec, 4),
            "baseline_seconds_per_graph": round(st.mean(g["baseline_seconds"] for g in test), 4),
            "n_mean": round(st.mean(g["G"].number_of_nodes() for g in test), 1),
            "m_mean": round(st.mean(g["G"].number_of_edges() for g in test), 1)}
    extra = [k for k in ("learned_best", "baseline_rnd") if k in keys]
    for key in ["learned", "greedy", "greedy_best6", "random_mean", "random_best6", "baseline"] + extra:
        summ[f"{key}_gap"] = round(st.mean(gap(g[key], g["opt"]) for g in test), 3)
    for key in ["learned", "greedy", "greedy_best6", "baseline"] + extra:
        summ[f"{key}_gap_proven"] = round(st.mean(gap(g[key], g["opt"]) for g in proven), 3) if proven else ""
    summ["learned_at_ref"] = sum(g["learned"] == g["opt"] for g in test)
    summ["greedy_at_ref"] = sum(g["greedy"] == g["opt"] for g in test)
    for other in ("greedy", "greedy_best6", "random_mean", "baseline"):
        w, t, l, p = compare(other)
        summ[f"vs_{other}"] = f"{w}/{t}/{l}"
        summ[f"vs_{other}_p"] = round(p, 5)
    if "learned_best" in keys:                              # N20: sampled best vs the baselines
        summ["samples"] = samples
        summ["learned_best_seconds_per_graph"] = round(sec_best, 4)
        for other in ["baseline"] + (["baseline_rnd"] if "baseline_rnd" in keys else []):
            w, t, l, p = compare(other, "learned_best")
            summ[f"best_vs_{other}"] = f"{w}/{t}/{l}"
            summ[f"best_vs_{other}_p"] = round(p, 5)
    w, _, l, p = compare("greedy")
    if milestone == "M1":
        passed = (summ["learned_gap"] < summ["random_mean_gap"] / 2
                  and summ["learned_gap"] <= summ["greedy_gap"] and w >= l)
    else:                                                   # M2 and M3
        passed = summ["learned_gap"] <= summ["greedy_gap"] and w > l and p < 0.05
    summ[f"{milestone}_pass"] = passed
    w, _, l, p = compare("baseline")
    summ["beats_baseline"] = w > l and p < 0.05
    if "learned_best" in keys:
        w, _, l, p = compare("baseline", "learned_best")
        summ["best_beats_baseline"] = w > l and p < 0.05
    (ROOT / "results" / f"{name}_summary.csv").unlink(missing_ok=True)
    append_row(ROOT / "results" / f"{name}_summary.csv", summ)
    log("TEST " + " ".join(f"{k}={v}" for k, v in summ.items()))
    log("wins/ties/losses are learned vs the other player, per graph (lower cost wins); "
        "gaps are to the proven optimum, else to the best cost known")
    for fam in sorted({g["family"] for g in test}):
        gs = [g for g in test if g["family"] == fam]
        log(f"  {fam}: graphs={len(gs)} proven={sum(g['proven'] for g in gs)} "
            f"learned {st.mean(gap(g['learned'], g['opt']) for g in gs):.2f}% "
            f"greedy {st.mean(gap(g['greedy'], g['opt']) for g in gs):.2f}% "
            f"greedy_best6 {st.mean(gap(g['greedy_best6'], g['opt']) for g in gs):.2f}% "
            f"baseline {st.mean(gap(g['baseline'], g['opt']) for g in gs):.1f}%")
    log(f"{milestone} {'PASSED' if passed else 'NOT PASSED'} ({name})")
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "m1.json"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--eval-every", type=float, default=None, help="minutes")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--val", type=int, default=None)
    ap.add_argument("--test", type=int, default=None)
    ap.add_argument("--exact-seconds", type=float, default=None, help="ILP time limit per graph")
    ap.add_argument("--init-from", default=None, help="start from this checkpoint's network weights")
    ap.add_argument("--test-only", default=None, metavar="CKPT", help="no training: test this checkpoint")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()
    cfg = json.loads(open(args.config).read())
    for key, val in (("name", args.name), ("minutes", args.minutes), ("eval_every_minutes", args.eval_every),
                     ("warmup", args.warmup), ("val_graphs", args.val), ("test_graphs", args.test),
                     ("exact_seconds", args.exact_seconds), ("init_from", args.init_from)):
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
    agent = Agent(device, cfg["hidden"], cfg["rounds"], cfg["lr"], cfg["gamma"], cfg["n_step"],
                  cfg["target_every"], cfg["grad_clip"], cfg["seed"])

    if args.test_only:
        load_weights(agent, args.test_only, device)
        log(f"test only: {args.test_only} as it is (no training)")
        test(cfg, agent, f"zero-shot {args.test_only}")
        return

    t0 = time.perf_counter()
    val = fixed_set(cfg, 10_000 + cfg["seed"], cfg["val_graphs"])
    references(val, cfg)
    for g in val:
        set_reference(g, ("greedy_best6", "random_best6") + (("baseline",) if cfg.get("val_ref_baseline") else ()))
    log(f"validation set: {len(val)} graphs, optimum proven for {sum(g['proven'] for g in val)} "
        f"({time.perf_counter() - t0:.0f} s); greedy gap {st.mean(gap(g['greedy'], g['opt']) for g in val):.2f}% "
        f"(best of 6: {st.mean(gap(g['greedy_best6'], g['opt']) for g in val):.2f}%), "
        f"random {st.mean(gap(g['random_mean'], g['opt']) for g in val):.1f}%")

    train(cfg, agent, val, ckdir, device)
    if not cfg.get("test_graphs"):
        log("no synthetic test set (N23: the held-out real graphs are tested by experiments.real_eval)")
        return
    agent.load_state_dict(torch.load(ckdir / "best.pt", map_location=device, weights_only=False)["agent"])
    log("testing the best checkpoint")
    test(cfg, agent, f"warm {cfg['init_from']}" if cfg.get("init_from") else "random weights")


if __name__ == "__main__":
    main()
