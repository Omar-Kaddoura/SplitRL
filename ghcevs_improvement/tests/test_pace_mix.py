"""Tests for the PACE follow-up (D52): split, leakage guards, training mix, evaluation set.
No training. Needs the PACE data (scripts/get_pace2021.sh); LFR checks are skipped without
the LFR build. Run: python3 -m tests.test_pace_mix  (or pytest)."""
import json
from pathlib import Path

import networkx as nx
import numpy as np

from src.generators import make
from src.generators.lfr import BINARY
from src.generators.pace import load_split, pace_graph, pace_instances
from src.rl.runners import sample_graph

ROOT = Path(__file__).resolve().parents[1]
ORIG = json.loads((ROOT / "configs/rl_pace_orig.json").read_text())
WIDE = json.loads((ROOT / "configs/rl_pace_wide.json").read_text())
EVAL = json.loads((ROOT / "configs/rl_pace_eval.json").read_text())
M2 = json.loads((ROOT / "configs/rl_m2.json").read_text())


def test_split_disjoint_and_matches_m3():
    s = load_split()
    assert len(s["train"]) == 12 and len(s["val"]) == 3 and len(s["test"]) == 31
    names = [x for part in s.values() for x in part]
    assert len(names) == len(set(names))
    m3 = {i.name for i in pace_instances(max_n=100) if i.params["n"] >= 41}
    assert set(s["test"]) == m3                                    # same graphs as M3's PACE group
    assert max(pace_graph(x).number_of_nodes() for x in s["train"] + s["val"]) <= 40


def test_arms_differ_only_in_mix():
    diff = {k for k in set(ORIG) | set(WIDE) if ORIG.get(k) != WIDE.get(k)}
    assert diff == {"name", "_comment", "train_graphs"}
    assert ORIG["train_graphs"] == M2["train_graphs"]              # orig = the M2 mix
    assert all(spec in WIDE["train_graphs"] for spec in ORIG["train_graphs"])


def test_pace_draws_only_training_graphs():
    s = load_split()
    hashes = lambda names: {nx.weisfeiler_lehman_graph_hash(pace_graph(x)) for x in names}
    train, held_out = hashes(s["train"]), hashes(s["val"] + s["test"] + s["reserve"])
    rng = np.random.default_rng(0)
    for _ in range(60):
        G = sample_graph(rng, [{"gen": "pace", "split": "train"}])
        h = nx.weisfeiler_lehman_graph_hash(G)
        assert h in train and h not in held_out                     # relabelled copy of a training graph
        assert sorted(G.nodes()) == list(range(G.number_of_nodes()))
    try:
        sample_graph(rng, [{"gen": "pace", "split": "test"}])
        raise AssertionError("drawing from the test split must fail")
    except ValueError:
        pass


def test_leak_guard_in_training():
    from experiments.train_rl import check_no_leak
    check_no_leak(ORIG); check_no_leak(WIDE); check_no_leak(M2)
    for bad in [dict(WIDE, val_pace=["exact014", "exact030"]),
                dict(WIDE, val_specs=WIDE["val_specs"] + [{"gen": "pace", "split": "train"}]),
                dict(WIDE, train_graphs=[{"gen": "pace", "split": "test"}])]:
        try:
            check_no_leak(bad)
            raise AssertionError("leak not caught")
        except SystemExit:
            pass


def test_old_configs_draw_the_same_graphs():
    """The M2 mix must give exactly the graphs the code before D52 gave."""
    def old(rng, specs):
        spec = dict(specs[int(rng.integers(len(specs)))])
        gen = spec.pop("gen")
        lo, hi = spec.pop("n")
        params = {"n": int(rng.integers(lo, hi + 1))}
        for k, v in spec.items():
            params[k] = float(rng.uniform(v[0], v[1])) if isinstance(v, list) else v
        return make(gen, int(rng.integers(1 << 30)), **params).graph
    r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    for _ in range(20):
        a, b = old(r1, M2["train_graphs"]), sample_graph(r2, M2["train_graphs"])
        assert sorted(a.edges()) == sorted(b.edges())


def test_wide_mix_draws():
    rng = np.random.default_rng(3)
    for spec in WIDE["train_graphs"]:
        if spec["gen"] == "lfr" and not BINARY.exists():
            print("  (LFR not built: skipped)")
            continue
        for _ in range(3):
            G = sample_graph(rng, [spec])
            assert 20 <= G.number_of_nodes() <= 40
            assert sorted(G.nodes()) == list(range(G.number_of_nodes()))


def test_validation_set_shared_and_held_out():
    from experiments.train_rl import validation
    cfg = dict(WIDE, val_graphs=4, val_specs=[s for s in WIDE["val_specs"] if s["gen"] != "lfr"])
    g1, _, tags = validation(cfg)
    g2, _, _ = validation(dict(cfg, seed=5, train_graphs=ORIG["train_graphs"]))   # other seed, other arm
    assert tags == ["synthetic"] * 4 + ["pace"] * 3
    assert all(sorted(a.edges()) == sorted(b.edges()) for a, b in zip(g1, g2))     # same graphs for every run


def test_eval_set():
    from experiments.eval_pace import agent_specs, test_graphs
    items = test_graphs(EVAL, "all")
    keys = {(x[1], x[2], x[3]) for x in items}
    assert len(keys) == len(items)
    pace = [x for x in items if x[1].startswith("pace:")]
    assert {x[1][5:] for x in pace} == set(load_split()["test"])
    assert items[:len(pace)] == pace                                # PACE (primary) first
    assert all(x[2] >= 41 for x in items)                          # all bigger than training
    assert len(items) - len(pace) == 10 * len(EVAL["synthetic_seeds"])
    specs = agent_specs(EVAL, [0, 1])
    assert specs["wide_s1"] == "configs/rl_pace_wide.json:pace_wide_s1" and "m2" in specs


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"all {len(tests)} tests passed")
