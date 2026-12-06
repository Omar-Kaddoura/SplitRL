"""N24: choose the checkpoint and the deviation margin delta (api.act) on the 6
validation graphs of the train half (experiments.pace.n24_split; never in the
training data, never test graphs). One full game per (checkpoint, delta, graph),
best score, in parallel processes on the CPU; every game is checked by
verify_episode. The references on the same graphs: the base player
(BiasedGreedyPolicy(--bias), deterministic and best of 5 with random ties) and
the in-game greedy. Chosen: the lowest mean of cost / base cost over the validation graphs
(every graph counts the same, as in the gaps of the test; ties: the larger delta).
Outputs: results/<name>_select.csv, checkpoints/<name>/best.pt (copy of the chosen
checkpoint) and checkpoints/<name>/best.json ({"ckpt", "delta", "bias", totals}).
Run: python3 -u -m experiments.n24_select --name n24_b1 --ckpts e10 e20 e30 --deltas 0 1 2 4 8 --bias 0.1 0 0
"""
import argparse
import json
import multiprocessing
import pickle
import shutil
import time

from experiments import ROOT, append_row, log

_AGENTS = {}


def job(args):
    kind, ckpt, delta, bias, name, G, hidden, rounds, seed = args
    from direct_conflict_rl.problems import make_game
    from direct_conflict_rl.verify import verify_episode
    t = time.perf_counter()
    if kind == "learned":
        import torch
        from direct_conflict_rl.api import play
        from direct_conflict_rl.dqn import Agent
        from experiments.train import load_weights
        torch.set_num_threads(1)
        if ckpt not in _AGENTS:
            ag = Agent("cpu", hidden, rounds, seed=0)
            load_weights(ag, ckpt, "cpu")
            ag.online.eval()
            _AGENTS[ckpt] = ag
        e = play(_AGENTS[ckpt], [make_game("cevs_top", G)], delta=delta, bias=bias)[0]
    else:
        from direct_conflict_rl.policies import BiasedGreedyPolicy, run_episode
        e = make_game("cevs_top", G)
        run_episode(e, BiasedGreedyPolicy((0, 0, 0) if kind == "greedy" else bias, seed=seed))
    ok = True
    try:
        verify_episode(G, e)
    except AssertionError:
        ok = False
    return kind, ckpt, delta, seed, name, e.k if ok else None, round(time.perf_counter() - t, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="checkpoint names in checkpoints/<name>/ (e10 ...)")
    ap.add_argument("--deltas", nargs="+", type=float, default=[0, 1, 2, 4, 8])
    ap.add_argument("--bias", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    from experiments.pace import n24_split
    val = n24_split()[1]
    ckdir = ROOT / "checkpoints" / a.name
    paths = {c: str(ckdir / (c if c.endswith(".pt") else f"{c}.pt")) for c in a.ckpts}
    bias = tuple(a.bias)
    big_first = sorted(val, key=lambda x: -x[2].number_of_edges())
    jobs = [("learned", paths[c], d, bias, name, G, a.hidden, a.rounds, None) for name, _, G in big_first
            for c in a.ckpts for d in a.deltas]
    jobs += [("base", "", 0, bias, name, G, 0, 0, s) for name, _, G in big_first for s in (None, 0, 1, 2, 3)]
    jobs += [("greedy", "", 0, bias, name, G, 0, 0, None) for name, _, G in big_first]
    log(f"N24 select: {len(a.ckpts)} checkpoints x {len(a.deltas)} deltas x {len(val)} validation graphs, "
        f"base player bias {bias}")
    res = {}
    with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
        for kind, ck, d, seed, name, k, sec in pool.imap_unordered(job, jobs):
            res[kind, ck, d, seed, name] = k
    base = {n: res["base", "", 0, None, n] for n, _, _ in val}
    base5 = {n: min(res["base", "", 0, s, n] for s in (None, 0, 1, 2, 3)) for n, _, _ in val}
    greedy = {n: res["greedy", "", 0, None, n] for n, _, _ in val}
    log("validation graphs: " + ", ".join(f"{n} (n={G.number_of_nodes()}): base {base[n]} base best5 {base5[n]} "
                                          f"in-game greedy {greedy[n]}" for n, _, G in val))
    tb, tb5, tg = sum(base.values()), sum(base5.values()), sum(greedy.values())
    out = ROOT / "results" / f"{a.name}_select.csv"
    out.unlink(missing_ok=True)
    best = None
    for c in a.ckpts:
        for d in a.deltas:
            ks = [res["learned", paths[c], d, None, n] for n, _, _ in val]
            if any(k is None for k in ks):
                log(f"{c} delta {d}: INVALID episode")
                continue
            total = sum(ks)
            score = sum(k / base[n] for k, (n, _, _) in zip(ks, val)) / len(val)
            w = sum(k < base[n] for k, (n, _, _) in zip(ks, val))
            lo = sum(k > base[n] for k, (n, _, _) in zip(ks, val))
            append_row(out, {"ckpt": c, "delta": d, "total": total, "score": round(score, 4), "base_total": tb,
                             "base_best5_total": tb5, "greedy_total": tg, "wins_vs_base": w, "losses_vs_base": lo,
                             "per_graph": " ".join(map(str, ks))})
            log(f"{c} delta {d}: mean cost / base {score:.4f}, total {total} (base {tb}, base best5 {tb5}, "
                f"in-game greedy {tg}) W/L vs base {w}/{lo} per graph {ks}")
            key = (score, -d)                  # mean per-graph ratio: every graph counts the same, as the test's gaps
            if best is None or key < best[0]:
                best = (key, c, d, total, score)
    if best is None:
        log("no valid choice")
        return
    _, c, d, total, score = best
    shutil.copy(paths[c], ckdir / "best.pt")
    (ckdir / "best.json").write_text(json.dumps({"ckpt": c, "delta": d, "bias": list(bias), "val_score": round(score, 4),
                                                 "val_total": total, "base_total": tb, "base_best5_total": tb5,
                                                 "greedy_total": tg}))
    log(f"chosen: {c} delta {d} (validation mean cost / base {score:.4f}, total {total}; base {tb}, "
        f"base best5 {tb5}, in-game greedy {tg})")


if __name__ == "__main__":
    main()
