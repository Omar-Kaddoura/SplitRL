"""N24: train the network on the rollout labels (approximate policy iteration,
src/direct_conflict_rl/api.py).

Data: pickled shards from experiments.n24_data (one or more folders); 5% of the
shards (whole runs of consecutive games) are held out.
Loss: per state, Q * m centred over the state's moves against minus the rollout
costs centred the same way (Huber); AdamW, cosine learning rate.
Checks after each epoch, on the held-out states: regret of the network's move
(its rollout cost minus the best one of the state) next to the greedy move's
regret, and how often the network's move is a best one. Full games on the
validation graphs, which choose the checkpoint and the deviation margin, are
played by experiments.n24_select (in parallel, after training).
Outputs: checkpoints/<name>/e<epoch>.pt every --save-every epochs and last.pt
(same format as experiments.train), results/<name>_curve.csv.
Run: python3 -u -m experiments.n24_train --data checkpoints/n24_data/r1 checkpoints/n24_data/r1b --name n24_api
"""
import argparse
import glob
import math
import pickle
import statistics as st
import time

import numpy as np
import torch

from experiments import ROOT, append_row, log
from experiments.train import load_weights
from direct_conflict_rl.api import base_index, centred_loss, choice_stats, listwise_loss
from direct_conflict_rl.dqn import Agent
from direct_conflict_rl.model import collate
from direct_conflict_rl.policies import GreedyPolicy, run_episode
from direct_conflict_rl.problems import make_game


def load(folders, holdout, seed):
    files = sorted(f for d in folders for f in glob.glob(f"{d}/*.pkl"))
    rng = np.random.default_rng(seed)
    test = set(rng.choice(len(files), size=max(1, int(round(holdout * len(files)))), replace=False).tolist())
    tr, ho = [], []
    for i, f in enumerate(files):
        rows = pickle.loads(open(f, "rb").read())
        (ho if i in test else tr).extend(rows)
    return tr, ho


def _greedy_refs(item):
    name, G = item
    e = make_game("cevs_top", G)
    run_episode(e, GreedyPolicy())
    ks = [e.k]
    for s in range(4):
        e2 = make_game("cevs_top", G)
        run_episode(e2, GreedyPolicy(seed=s))
        ks.append(e2.k)
    return {"graph": name, "n": G.number_of_nodes(), "m": G.number_of_edges(), "greedy": ks[0], "greedy_best5": min(ks)}


def val_references(val):
    """Greedy (deterministic) and randomised greedy best of 5 on the validation graphs
    (one process per graph; cached per graph name)."""
    import multiprocessing
    path = ROOT / "checkpoints" / "n24_data" / "val_refs.pkl"
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = [(name, G) for name, _, G in val if name not in cache]
    if todo:
        with multiprocessing.get_context("spawn").Pool(len(todo)) as pool:
            for r in pool.map(_greedy_refs, todo):
                cache[r["graph"]] = r
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cache))
    return [cache[name] for name, _, _ in val]


def loss_fn(a, q, g, part):
    costs, ms = [r[1] for r in part], [r[2] for r in part]
    if a.loss == "ce":
        return listwise_loss(q, g, costs, ms, a.tau, a.clip)
    return centred_loss(q, g, costs, ms, a.clip)


def evaluate_states(a, agent, rows, device, batch=64):
    """Held-out loss and (capped regret network, capped regret greedy, % network move best,
    % greedy move best, % network move better than the greedy move, % worse)."""
    agent.online.eval()
    losses, stats = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            g = collate([r[0] for r in part], device)
            q = agent.online(g)
            losses.append(loss_fn(a, q, g, part).item())
            stats += choice_stats(q, g, [r[1] for r in part], [base_index(r[0], a.bias) for r in part])
    agent.online.train()
    s = np.array(stats, dtype=float)
    return st.mean(losses), s[:, 0].mean(), s[:, 1].mean(), *(100 * s[:, 2:].mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--name", default="n24_api")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--loss", default="huber", choices=("huber", "ce"))
    ap.add_argument("--clip", type=float, default=None, help="cap rollout costs at best + clip (operations)")
    ap.add_argument("--tau", type=float, default=1.0, help="ce: target softmax(-cost / tau)")
    ap.add_argument("--bias", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="base player of the labels (N24)")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    ckdir = ROOT / "checkpoints" / a.name
    ckdir.mkdir(parents=True, exist_ok=True)
    curve = ROOT / "results" / f"{a.name}_curve.csv"
    curve.unlink(missing_ok=True)
    log(f"{a.name}: device={device} {vars(a)}")

    tr, ho = load(a.data, a.holdout, a.seed)
    log(f"data: {len(tr)} training states, {len(ho)} held out; moves per state {st.mean(len(r[1]) for r in tr):.1f}; "
        f"base move not best in {100 * st.mean(float(r[1][base_index(r[0], a.bias)] > r[1].min()) for r in tr):.1f}% of states")
    agent = Agent(device, a.hidden, a.rounds, lr=a.lr, seed=a.seed)
    if a.init_from:
        load_weights(agent, a.init_from, device)
        log(f"start from {a.init_from}")
    steps_per_epoch = math.ceil(len(tr) / a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(agent.opt, T_max=a.epochs * steps_per_epoch, eta_min=a.lr / 20)
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()

    def check(epoch, train_loss):
        hl, reg_net, reg_greedy, pbest, gbest, better, worse = evaluate_states(a, agent, ho, device)
        row = {"epoch": epoch, "minutes": round((time.perf_counter() - t0) / 60, 1), "train_loss": round(train_loss, 4),
               "holdout_loss": round(hl, 4), "regret_net": round(reg_net, 3), "regret_greedy": round(reg_greedy, 3),
               "net_best_pct": round(pbest, 1), "greedy_best_pct": round(gbest, 1),
               "net_better_pct": round(better, 1), "net_worse_pct": round(worse, 1)}
        append_row(curve, row)
        log(f"epoch {epoch} ({row['minutes']} min) loss {train_loss:.4f} | held-out loss {hl:.4f}, capped regret "
            f"network {reg_net:.3f} vs greedy {reg_greedy:.3f} ops/state, move best: network {pbest:.1f}% greedy "
            f"{gbest:.1f}%; network move better than greedy's {better:.1f}%, worse {worse:.1f}%")
        state = {"agent": agent.state_dict(), "epoch": epoch, "hidden": a.hidden, "rounds": a.rounds, "data": a.data}
        torch.save(state, ckdir / "last.pt")
        if epoch > 0 and (epoch % a.save_every == 0 or epoch == a.epochs):
            torch.save(state, ckdir / f"e{epoch}.pt")

    check(0, float("nan"))
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(tr))
        losses = []
        for i in range(0, len(order), a.batch):
            part = [tr[j] for j in order[i:i + a.batch]]
            g = collate([r[0] for r in part], device)
            loss = loss_fn(a, agent.online(g), g, part)
            agent.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.online.parameters(), 10.0)
            agent.opt.step()
            sched.step()
            losses.append(loss.item())
        check(epoch, st.mean(losses))
        if (time.perf_counter() - t0) / 60 > a.minutes and epoch < a.epochs:
            torch.save({"agent": agent.state_dict(), "epoch": epoch, "hidden": a.hidden, "rounds": a.rounds,
                        "data": a.data}, ckdir / f"e{epoch}.pt")
            log(f"time budget reached after epoch {epoch}")
            break
    log("training done")


if __name__ == "__main__":
    main()
