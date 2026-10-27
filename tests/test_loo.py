"""Leave-one-type-out configs (D65): each equals the wide mix minus one type, in training AND
validation. No training. Run: python3 -m tests.test_loo  (or pytest)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDE = json.loads((ROOT / "configs/rl_pace_wide.json").read_text())
EVAL = json.loads((ROOT / "configs/rl_loo_eval.json").read_text())


def loo(t):
    return json.loads((ROOT / f"configs/rl_loo_{t}.json").read_text())


def test_types_cover_the_wide_mix():
    assert sorted(EVAL["types"]) == sorted({s["gen"] for s in WIDE["train_graphs"]})
    assert sorted(EVAL["families"]) == sorted(t for t in EVAL["types"] if t != "pace")


def test_each_config_is_wide_minus_one_type():
    for t in EVAL["types"]:
        c = loo(t)
        allowed = {"name", "_comment", "train_graphs", "val_specs"} | ({"val_pace"} if t == "pace" else set())
        assert {k for k in set(c) | set(WIDE) if c.get(k) != WIDE.get(k)} <= allowed, t
        assert c["name"] == f"loo_{t}" and c["env_steps"] == WIDE["env_steps"] and c["seed"] == WIDE["seed"]
        assert c["train_graphs"] == [s for s in WIDE["train_graphs"] if s["gen"] != t]
        assert c["val_specs"] == [s for s in WIDE["val_specs"] if s["gen"] != t]
        assert all(s["gen"] != t for s in c["train_graphs"] + c["val_specs"])
        assert c.get("val_pace") == ([] if t == "pace" else WIDE["val_pace"])


def test_leak_guard():
    from experiments.train_rl import check_no_leak
    for t in EVAL["types"]:
        check_no_leak(loo(t))


def test_eval_graphs_are_new_seeds():
    used = {300, 301, 302} | set(range(300, 315)) | set(range(400, 405))   # M3 / PACE-mix / scale test seeds
    assert not used & set(EVAL["graph_seeds"])


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
