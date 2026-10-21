"""Step 3: does CPU inference close the PACE gap? [D55]

The step profile (D54) showed the learned player's network costs about 4 ms
per step on the GPU (fixed start-up cost of each call) but 0.7-1.5 ms on the
CPU with one thread, with the same choices. Here the wide-arm agents
(pace_wide_s0-2) play on the CPU ('wcpu_s<seed>') and, for comparison, on the
GPU ('wgpu_s<seed>').

  --part speed    games only: PACE train + val graphs (n 20-40), 0.3 n s, greedy
                  team vs wcpu teams vs wgpu_s0 team. Gate: mean over graphs and
                  seeds of (wcpu games / greedy games) >= speed_gate; exit code 3
                  if it fails (then the reserve is not opened).
  --part reserve  primary: the sealed PACE reserve exact051-056, the M3 routine
                  (experiments/eval_m3.evaluate_graph) at 0.1 n and 0.3 n s.
  --part test31   secondary: the 31 PACE test graphs again, CPU agents only, 0.3 n s.
Rows appended per graph (resumable): results/speed_<part>.csv; summary on
stdout and results/speed_<part>_summary.csv. Run alone on the machine.
Run: python3 -u -m experiments.eval_speed --part speed|reserve|test31 [--summary-only] [--limit N]
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
import traceback
from datetime import datetime

import networkx as nx
import torch

from experiments.common import ROOT, append_row, load_done
from experiments.eval_fair import GREEDY_VARIANTS
from experiments.eval_large import load_agents
from experiments.eval_m3 import evaluate_graph
from experiments.eval_pace import check_finished, gap, paired
from src.generators.pace import load_split, pace_graph
from src.heuristics.ghcevs import ghcevs
from src.rl.dqn import LearnedPolicy
from src.rl.policies import GreedyPolicy
from src.rl.runners import play_time

KEYS = ["family", "n", "seed"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load(cfg, part):
    """{'wcpu_s0': (best, snaps), ..., 'wgpu_s0': ...}"""
    name = json.loads((ROOT / cfg["arm"]).read_text())["name"]
    runs = {s: f"{cfg['arm']}:{name}_s{s}" for s in cfg["seeds"]}
    check_finished({f"s{s}": spec for s, spec in runs.items()})
    out = {}
    for dev in part["devices"]:
        seeds = cfg["seeds"] if dev == "cpu" else part["gpu_seeds"]
        if dev == "gpu" and not torch.cuda.is_available():
            raise SystemExit("no GPU found, but this part compares CPU and GPU inference")
        loaded = load_agents([runs[s] for s in seeds], "cpu" if dev == "cpu" else "cuda", cfg["ensemble"])
        out.update({f"w{dev}_s{s}": a for s, a in zip(seeds, loaded.values())})
    return out


def speed_row(G, agents, cfg, part):
    """Games played in 0.3 n s by the greedy team and each agent team (k recorded, not analysed)."""
    n, ef = G.number_of_nodes(), cfg["episode_factor"]
    start = ghcevs(G).clusters
    b = part["time_budget_per_node"][0] * n
    row = {}
    makers = {"greedy": lambda i: GreedyPolicy(tabu=GREEDY_VARIANTS[i % 10][0], eps=GREEDY_VARIANTS[i % 10][1], seed=i)}
    for name, (_, snaps) in agents.items():
        makers[name] = lambda i, s=snaps: LearnedPolicy(s[i % len(s)], eps=0.0 if i < len(s) else 0.05)
    for name, make in makers.items():
        k, _, games, steps = play_time(G, make, start, b, ef)
        row[f"{name}_k"], row[f"{name}_games"], row[f"{name}_steps"] = k, games, steps
    return row


def graphs(part):
    s = load_split()
    return [("pace:" + x, lambda x=x: pace_graph(x).copy()) for p in part["pace"] for x in s[p]]


def summary_speed(rows, cfg):
    cpu = [c[:-6] for c in rows[0] if c.startswith("wcpu") and c.endswith("_games")]
    gpu = [c[:-6] for c in rows[0] if c.startswith("wgpu") and c.endswith("_games")]
    ratio = lambda c: st.mean(int(r[f"{c}_steps"]) / max(1, int(r["greedy_steps"])) for r in rows)
    print(f"\nSpeed check, {len(rows)} graphs, 0.3 n s. Steps played relative to the greedy team (1.0 = as fast):")
    for c in ["greedy"] + cpu + gpu:
        print(f"  {c:10s} games {st.mean(int(r[c + '_games']) for r in rows):6.1f}  "
              f"steps {st.mean(int(r[c + '_steps']) for r in rows):8.0f}  ratio {ratio(c):.2f}")
    r_cpu = st.mean(ratio(c) for c in cpu)
    ok = r_cpu >= cfg["speed_gate"]
    print(f"CPU teams: mean ratio {r_cpu:.2f} (gate {cfg['speed_gate']}): {'PASS' if ok else 'FAIL'}")
    return [dict(kind="speed", a=c, ratio_vs_greedy=round(ratio(c), 3)) for c in ["greedy"] + cpu + gpu] + \
           [dict(kind="gate", a="wcpu (mean)", ratio_vs_greedy=round(r_cpu, 3), result="PASS" if ok else "FAIL")], ok


def summary_eval(rows, cfg, part, label):
    tags = [f"t{f:g}n" for f in part["time_budget_per_node"]]
    devs = part["devices"]
    seeds = {d: (cfg["seeds"] if d == "cpu" else part["gpu_seeds"]) for d in devs}
    arm = lambda r, d, tag: st.mean(gap(r, f"w{d}_s{s}_{tag}") for s in seeds[d])
    out = []
    print(f"\n{label}: {len(rows)} graphs. % above the best answer of this run (mean; lower is better); "
          f"wcpu/wgpu = mean over seeds {cfg['seeds']}")
    for tag in ["h1"] + tags:
        cols = {f"w{d}": [arm(r, d, tag) for r in rows] for d in devs}
        cols["greedy"] = [gap(r, f"greedy_{tag}") for r in rows]
        if tag != "h1":
            cols.update(ils=[gap(r, f"ils_{tag}") for r in rows], bestofn=[gap(r, f"bestofn_{tag}") for r in rows])
        print(f"[{tag}] " + "  ".join(f"{c} {st.mean(v):.2f}" for c, v in cols.items()))
        for c, v in cols.items():
            out.append(dict(kind="gap", budget=tag, a=c, mean_gap_a=round(st.mean(v), 3), graphs=len(rows), label=label))
        pairs = [("wcpu", "greedy")] + ([("wgpu", "greedy"), ("wcpu", "wgpu")] if "gpu" in devs else []) + \
                ([("wcpu", "ils")] if tag != "h1" else [])
        for a, b in pairs:
            w, t, l, p = paired(cols[a], cols[b])
            print(f"   {a} vs {b}: {w}/{t}/{l} p={p:.3g}")
            out.append(dict(kind="pair", budget=tag, a=a, b=b, mean_gap_a=round(st.mean(cols[a]), 3),
                            mean_gap_b=round(st.mean(cols[b]), 3), wins=w, ties=t, losses=l, p=f"{p:.3g}",
                            graphs=len(rows), label=label))
        for s in cfg["seeds"]:
            w, t, l, p = paired([gap(r, f"wcpu_s{s}_{tag}") for r in rows], cols["greedy"])
            print(f"   wcpu_s{s} vs greedy: {w}/{t}/{l} p={p:.3g}")
            out.append(dict(kind="pair_seed", budget=tag, a=f"wcpu_s{s}", b="greedy", wins=w, ties=t, losses=l,
                            p=f"{p:.3g}", graphs=len(rows), label=label))
    for tag in tags:
        g = [c for c in rows[0] if c.endswith(f"_{tag}_games")]
        print(f"Games at {tag}: " + ", ".join(f"{c[:-len(tag) - 7]} {st.mean(float(r[c]) for r in rows):.1f}" for c in g))
    return out


def write_summary(path, out_rows):
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"summary written to {path.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_speed_eval.json")
    p.add_argument("--part", choices=["speed", "reserve", "test31"], required=True)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    p.add_argument("--out", help="output name (default speed_<part>)")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    part = cfg["parts"][a.part]
    torch.set_num_threads(cfg["threads"])
    out = ROOT / f"results/{a.out or 'speed_' + a.part}.csv"
    if not a.summary_only:
        agents = load(cfg, part)
        log(f"torch threads {torch.get_num_threads()}; agents: {', '.join(agents)}")
        done = load_done(out, KEYS)
        todo = [x for x in graphs(part) if x[0] not in {k[0] for k in done}]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{len(done)} graphs done, {len(todo)} to go")
        t0 = time.perf_counter()
        for i, (fam, build) in enumerate(todo, 1):
            t1 = time.perf_counter()
            G = build()
            row = dict(family=fam, n=G.number_of_nodes(), seed=0, m=G.number_of_edges(),
                       density=round(nx.density(G), 3))
            try:
                if a.part == "speed":
                    row.update(speed_row(G, agents, cfg, part))
                else:
                    row.update(evaluate_graph(G, agents, {"episode_factor": cfg["episode_factor"],
                                                          "time_budget_per_node": part["time_budget_per_node"]}))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            if row["error"]:
                msg = "ERROR " + row["error"][-200:]
            elif a.part == "speed":
                msg = " ".join(f"{c} {row[c + '_games']}g" for c in ["greedy", *agents])
            else:
                tag = f"t{part['time_budget_per_node'][-1]:g}n"
                msg = f"best {row['best_known']} | {tag}: greedy {row['greedy_' + tag]} " + \
                      " ".join(f"{c} {row[f'{c}_{tag}']}" for c in agents) + f" ils {row['ils_' + tag]}"
            log(f"{i}/{len(todo)} {fam} n={row['n']}: {msg} [{row['t_total']}s; about {eta / 60:.0f} min left]")
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    summ = out.with_name(out.stem + "_summary.csv")
    if a.part == "speed":
        out_rows, ok = summary_speed(rows, cfg)
        write_summary(summ, out_rows)
        sys.exit(0 if ok else 3)
    label = {"reserve": "PRIMARY: sealed PACE reserve", "test31": "SECONDARY: 31 PACE test graphs (seen twice before)"}[a.part]
    write_summary(summ, summary_eval(rows, cfg, part, label))


if __name__ == "__main__":
    main()
