"""The D64 budget rule of experiments/eval_scale.py.
Run: python3 -m tests.test_scale  (or pytest)."""
from experiments.eval_scale import budget_of

CFG = dict(time_budget_per_node=0.3, min_full_games=2, episode_factor=2, max_budget=900, max_ghcevs_seconds=900)


def probe(n, greedy_ms, learned_ms, t_ghcevs=1.0, error=""):
    return dict(n=str(n), greedy_ms=str(greedy_ms), learned_ms=str(learned_ms), t_ghcevs=str(t_ghcevs), error=error)


def test_budget_rule():
    assert budget_of(probe(200, 5, 20), CFG) == (60, "")            # 2 games x 400 steps x 20 ms = 16 s < 0.3 n
    assert budget_of(probe(500, 10, 200), CFG) == (400, "")         # raised: 2 x 1000 x 0.2 s
    assert budget_of(probe(1000, 10, 300), CFG) == (900, "")        # capped; one game (600 s) still fits
    b, why = budget_of(probe(1000, 10, 500), CFG)                   # one game = 1000 s > cap
    assert b is None and "max_budget" in why
    b, why = budget_of(probe(1000, 10, 10, t_ghcevs=1000), CFG)
    assert b is None and "GHCEVS" in why
    b, why = budget_of(probe(1000, 10, 10, error="boom"), CFG)
    assert b is None and "probe failed" in why


if __name__ == "__main__":
    test_budget_rule()
    print("ok test_budget_rule")
