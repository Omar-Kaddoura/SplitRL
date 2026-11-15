"""
Best possible play of the game on tiny graphs, by breadth-first search over
its states (checkpoint M0, decision N10).

Question: do the game's rules (candidate operations, the fixed split rule,
locks, copies apart) still allow an optimal CEVS solution? Compare
`best_game_cost(G)` with the exact optimum from the cover ILP.
"""
from __future__ import annotations

import time

import networkx as nx

from direct_conflict_rl.env import ConflictEnv


class SearchLimit(Exception):
    """The search needed more states or time than allowed."""


def best_game_cost(G: nx.Graph, max_depth, max_states=300_000, max_seconds=120):
    """Fewest operations with which the game can solve G, searched up to
    max_depth. Returns (cost, ops), or (None, None) if every solution needs
    more than max_depth operations. Raises SearchLimit on the state/time cap.
    The budget rule is switched off (it never helps: it only adds deletions)."""
    env = ConflictEnv(G, budget_factor=1e9)
    if env.done:
        return 0, []
    deadline = time.monotonic() + max_seconds
    seen = {env.key()}
    layer = [env]
    for depth in range(1, max_depth + 1):
        nxt = []
        for state in layer:
            for i in range(len(state.candidates())):
                child = state.clone()
                child.step(i)
                if child.done:
                    return depth, child.ops
                key = child.key()
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > max_states or time.monotonic() > deadline:
                    raise SearchLimit(f"limit reached at depth {depth} ({len(seen)} states)")
                nxt.append(child)
        layer = nxt
    return None, None
