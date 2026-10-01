"""Graph generators. `make(family, seed, **params)` builds one Instance."""
from src.generators.base import Instance, certificate
from src.generators.lfr import lfr
from src.generators.planted import planted
from src.generators.random_graphs import ba, er, ws

FAMILIES = {"planted": planted, "er": er, "ba": ba, "ws": ws, "lfr": lfr}


def make(family, seed, **params) -> Instance:
    return FAMILIES[family](seed=seed, **params)


def from_config(cfg, family, n, seed) -> Instance:
    """Build an instance of `family` with n nodes from a configs/generators.json dict."""
    p = dict(cfg["families"][family])
    gen = p.pop("gen", family)                     # a preset may reuse another generator
    p = {k: (v[str(n)] if isinstance(v, dict) else v) for k, v in p.items()}
    if gen == "lfr":
        p["on"] = round(p.pop("on_frac") * n)
        inst = make(gen, seed, N=n, **p)
    else:
        inst = make(gen, seed, n=n, **p)
    inst.family = family
    return inst
