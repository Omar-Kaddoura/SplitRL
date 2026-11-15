"""PACE follow-up: does a wider training mix fix the PACE weakness of M3? [D52]

Agents: arm x seed, trained by experiments/train_rl.py with the same step
budget, validation set and seeds (runs pace_orig_s<seed>, pace_wide_s<seed>),
plus the M2/M3 Version A agent m2 as a reference. Test graphs: the 31 PACE
'test' graphs of configs/pace_split.json (= M3's PACE group, never used in
training or validation), then a small synthetic non-regression subset of the
M3 graphs. Per graph the M3 routine (experiments/eval_m3.evaluate_graph):
equal steps (one game of 2n steps; greedy and each agent's best.pt) and equal
time (0.3 n s; greedy team of 10 different players, each agent's 10-snapshot
team, our iterated local search, best-of-N GHCEVS), all from GHCEVS's
clusters. Reference: best answer of any method in this run.

Equal time is wall-clock: run this alone on the machine (no training).
Rows appended per graph (resumable): results/<out>_eval.csv; summary table
on stdout and results/<out>_summary.csv. A run with one seed is labelled
exploratory.
Run: python3 -u -m experiments.eval_pace [--seeds 0 1 2] [--out pace_mix] [--part pace|synthetic|all]
         [--no-ref] [--limit N] [--allow-unfinished] [--summary-only]
"""
import argparse
import csv
import json
import statistics as st
import time
import traceback
from datetime import datetime
from itertools import zip_longest

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.common import ROOT, append_row, load_done
from experiments.eval_large import load_agents
from experiments.eval_m3 import evaluate_graph
from src.generators import from_config
from src.generators.pace import load_split, pace_graph

KEYS = ["family", "n", "seed"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def agent_specs(cfg, seeds, ref=True):
    """{column name: 'configs/x.json:run'}, e.g. {'orig_s0': 'configs/rl_pace_orig.json:pace_orig_s0'}."""
    out = {}
    for arm, path in cfg["arms"].items():
        name = json.loads((ROOT / path).read_text())["name"]
        for s in seeds:
            out[f"{arm}_s{s}"] = f"{path}:{name}_s{s}"
    if ref:
        out.update(cfg.get("reference", {}))
    return out


def check_finished(specs):
    """Every agent must have used its whole step budget (no half-trained agent is evaluated)."""
    for col, spec in specs.items():
        path, _, run = spec.partition(":")
        budget = json.loads((ROOT / path).read_text()).get("env_steps")
        ckpt = ROOT / "checkpoints" / run / "ckpt.pt"
        if budget is None:
            continue                                   # reference agent with a time budget (m2)
        if not ckpt.exists():
            raise SystemExit(f"{col}: {ckpt} missing (not trained)")
        steps = torch.load(ckpt, map_location="cpu")["env_steps"]
        if steps < budget:
            raise SystemExit(f"{col}: trained {steps} of {budget} steps; finish training first "
                             "(or --allow-unfinished for a smoke test)")


def test_graphs(cfg, part):
    """(group, family, n, seed, build): PACE test graphs first, then synthetic, interleaved."""
    items = []
    if part in ("pace", "all"):
        for name in load_split()[cfg["pace_part"]]:
            G = pace_graph(name)
            n = G.number_of_nodes()
            items.append((pace_group(n), "pace:" + name, n, 0, lambda G=G: G.copy()))
    if part in ("synthetic", "all"):
        groups = []
        for fam, spec in cfg["synthetic"].items():
            spec = dict(spec)
            sizes = spec.pop("sizes")
            fams = {"families": {fam: spec}}
            for n in sizes:
                groups.append([(f"{fam} n={n}", fam, n, s,
                                lambda f=fam, n=n, s=s, fams=fams: from_config(fams, f, n, s).graph)
                               for s in cfg["synthetic_seeds"]])
        items += [x for tier in zip_longest(*groups) for x in tier if x is not None]
    return items


def pace_group(n):
    return "PACE test n=" + ("50-70" if n <= 70 else "80-100")


def group_of(r):
    return pace_group(int(r["n"])) if r["family"].startswith("pace:") else f"{r['family']} n={r['n']}"


def gap(r, c):
    return 100 * (int(r[c]) - int(r["best_known"])) / max(int(r["best_known"]), 1)


def paired(x, y):
    """Wins/ties/losses of x against y (lower is better) and the Wilcoxon p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w, t, l = int((x < y).sum()), int((x == y).sum()), int((x > y).sum())
    try:
        p = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
    except ValueError:
        p = float("nan")
    return w, t, l, p


def summary(out, cfg):
    rows = [r for r in load_done(out, KEYS).values() if not r.get("error")]
    if not rows:
        print("no finished rows yet")
        return
    cols = rows[0].keys()
    seeds = sorted({int(c.split("_s")[1].split("_")[0]) for c in cols
                    if any(c.startswith(f"{a}_s") for a in cfg["arms"]) and c.endswith("_h1")})
    label = (f"EXPLORATORY: single training seed ({seeds[0]})" if len(seeds) == 1
             else f"{len(seeds)} training seeds {seeds}")
    tags = ["h1"] + [f"t{f:g}n" for f in cfg["time_budget_per_node"]]
    refs = [c for c in cfg.get("reference", {}) if f"{c}_h1" in cols]
    parts = {"PACE test (all)": [r for r in rows if r["family"].startswith("pace:")],
             "synthetic (all)": [r for r in rows if not r["family"].startswith("pace:")]}
    for g in sorted({group_of(r) for r in rows}):
        parts[g] = [r for r in rows if group_of(r) == g]
    parts = {g: R for g, R in parts.items() if R}

    def arm_gap(r, arm, tag):                       # mean over seeds, per graph
        return st.mean(gap(r, f"{arm}_s{s}_{tag}") for s in seeds)

    out_rows = []
    print(f"\n{label}.  % above the best answer on that graph (mean; lower is better). "
          f"orig/wide = mean over seeds; h1 = equal steps, single player; t = equal time, teams")
    for tag in tags:
        others = ["greedy"] + (["ils", "bestofn"] if tag != "h1" else []) + refs
        print(f"\n[{tag}] {'graphs':22s} {'#':>3s} {'orig':>7s} {'wide':>7s} " + " ".join(f"{o:>8s}" for o in others)
              + f"  {'wide vs orig (w/t/l, p)':>26s}  {'orig vs greedy':>22s}  {'wide vs greedy':>22s}")
        for g, R in parts.items():
            go = [arm_gap(r, "orig", tag) for r in R]
            gw = [arm_gap(r, "wide", tag) for r in R]
            g_oth = {o: [gap(r, f"{o}_{tag}") for r in R] for o in others}
            pw = paired(gw, go)
            po = paired(go, g_oth["greedy"])
            pg = paired(gw, g_oth["greedy"])
            cells = [f"{w}/{t}/{l} p={p:.2g}" for w, t, l, p in (pw, po, pg)]
            print(f"[{tag}] {g:22s} {len(R):3d} {st.mean(go):7.2f} {st.mean(gw):7.2f} "
                  + " ".join(f"{st.mean(v):8.2f}" for v in g_oth.values())
                  + f"  {cells[0]:>26s}  {cells[1]:>22s}  {cells[2]:>22s}")
            for name, v in [("orig", go), ("wide", gw), *g_oth.items()]:
                out_rows.append(dict(kind="gap", group=g, graphs=len(R), budget=tag, a=name, b="",
                                     mean_gap_a=round(st.mean(v), 3), mean_gap_b="", wins="", ties="",
                                     losses="", p="", seeds=len(seeds), label=label))
            for a, b, va, vb, res in [("wide", "orig", gw, go, pw), ("orig", "greedy", go, g_oth["greedy"], po),
                                      ("wide", "greedy", gw, g_oth["greedy"], pg)] + \
                    ([("orig", "ils", go, g_oth["ils"], paired(go, g_oth["ils"])),
                      ("wide", "ils", gw, g_oth["ils"], paired(gw, g_oth["ils"]))] if tag != "h1" else []):
                out_rows.append(dict(kind="pair", group=g, graphs=len(R), budget=tag, a=a, b=b,
                                     mean_gap_a=round(st.mean(va), 3), mean_gap_b=round(st.mean(vb), 3),
                                     wins=res[0], ties=res[1], losses=res[2], p=f"{res[3]:.3g}",
                                     seeds=len(seeds), label=label))
    # per seed: is the direction the same for every seed? (same graphs, same seed pair)
    print("\nPer seed, wide vs orig (w/t/l on k, Wilcoxon p):")
    for g in [g for g in ("PACE test (all)", "synthetic (all)") if g in parts]:
        R = parts[g]
        for tag in tags:
            cells = []
            for s in seeds:
                res = paired([int(r[f"wide_s{s}_{tag}"]) for r in R], [int(r[f"orig_s{s}_{tag}"]) for r in R])
                cells.append(f"s{s} {res[0]}/{res[1]}/{res[2]} p={res[3]:.2g}")
                out_rows.append(dict(kind="pair_seed", group=g, graphs=len(R), budget=tag, a=f"wide_s{s}",
                                     b=f"orig_s{s}",
                                     mean_gap_a=round(st.mean(gap(r, f"wide_s{s}_{tag}") for r in R), 3),
                                     mean_gap_b=round(st.mean(gap(r, f"orig_s{s}_{tag}") for r in R), 3),
                                     wins=res[0], ties=res[1], losses=res[2], p=f"{res[3]:.3g}",
                                     seeds=1, label=label))
            print(f"  {g:18s} [{tag}] " + "   ".join(cells))
    games = [c for c in cols if c.endswith("_games")]
    for g in [g for g in ("PACE test (all)", "synthetic (all)") if g in parts]:
        print(f"Games in the time budget, {g}: " + ", ".join(
            f"{c[:-6]} {st.mean(float(r[c]) for r in parts[g]):.1f}" for c in games))
    summ = out.with_name(out.name.replace("_eval.csv", "_summary.csv"))
    with open(summ, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nsummary written to {summ.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rl_pace_eval.json")
    p.add_argument("--seeds", type=int, nargs="+", help="training seeds to evaluate (default from config)")
    p.add_argument("--out", help="output name (default from config), e.g. pace_mix_s0")
    p.add_argument("--part", choices=["pace", "synthetic", "all"], default="all")
    p.add_argument("--no-ref", action="store_true", help="leave out the reference agent m2")
    p.add_argument("--limit", type=int, help="only the first N graphs (smoke test)")
    p.add_argument("--allow-unfinished", action="store_true", help="evaluate agents that did not finish training")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    seeds = a.seeds or cfg["seeds"]
    out = ROOT / f"results/{a.out or cfg['name']}_eval.csv"
    if not a.summary_only:
        specs = agent_specs(cfg, seeds, ref=not a.no_ref)
        if not a.allow_unfinished:
            check_finished(specs)
        if out.exists():                           # resuming: the same agents, or the columns would not line up
            header = out.read_text().splitlines()[0].split(",")
            have = {c[:-3] for c in header if c.endswith("_h1") and c != "greedy_h1"}
            if have != set(specs):
                raise SystemExit(f"{out.name} has agents {sorted(have)}, this run {sorted(specs)}; "
                                 "use another --out")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"device {device}; agents: {', '.join(f'{c} = {s}' for c, s in specs.items())}")
        loaded = load_agents(list(specs.values()), device, cfg["ensemble"])
        agents = dict(zip(specs, loaded.values()))
        done = load_done(out, KEYS)
        todo = [x for x in test_graphs(cfg, a.part) if (x[1], str(x[2]), str(x[3])) not in done]
        if a.limit:
            todo = todo[:a.limit]
        per_n = sum(cfg["time_budget_per_node"]) * (len(agents) + 3) + 0.06 * (len(agents) + 1)
        log(f"{len(done)} graphs done, {len(todo)} to go (about {sum(per_n * x[2] for x in todo) / 3600:.1f} h)")
        t0 = time.perf_counter()
        tag = f"t{cfg['time_budget_per_node'][-1]:g}n"
        for i, (group, fam, n, seed, build) in enumerate(todo, 1):
            row = dict(family=fam, n=n, seed=seed)
            t1 = time.perf_counter()
            try:
                G = build()
                row.update(m=G.number_of_edges(), density=round(nx.density(G), 3))
                row.update(evaluate_graph(G, agents, cfg))
                row["error"] = ""
            except Exception:
                row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")[:400]
            row["t_total"] = round(time.perf_counter() - t1, 1)
            append_row(out, row)
            eta = (time.perf_counter() - t0) / i * (len(todo) - i)
            msg = "ERROR " + row["error"][-200:] if row["error"] else (
                f"best {row['best_known']} | {tag}: greedy {row['greedy_' + tag]} ils {row['ils_' + tag]} | "
                + " ".join(f"{c} {row[f'{c}_{tag}']}" for c in agents))
            log(f"{i}/{len(todo)} {group} {fam} seed={seed}: {msg} [{row['t_total']}s; about {eta / 3600:.1f} h left]")
    summary(out, cfg)


if __name__ == "__main__":
    main()
