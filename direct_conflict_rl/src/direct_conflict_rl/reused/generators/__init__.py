"""Graph generators copied from ghcevs_improvement (LFR and PACE not copied yet).
`make(family, seed, **params)` builds one Instance."""
from direct_conflict_rl.reused.generators.base import Instance, certificate
from direct_conflict_rl.reused.generators.planted import planted
from direct_conflict_rl.reused.generators.random_graphs import ba, er, ws

FAMILIES = {"planted": planted, "er": er, "ba": ba, "ws": ws}


def make(family, seed, **params) -> Instance:
    return FAMILIES[family](seed=seed, **params)
