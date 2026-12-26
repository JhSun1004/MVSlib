"""Plugins are registered explicitly by trusted Python imports, never from config paths."""
from collections import defaultdict

STAGES = ("feature","candidate","match","aggregate","regularize","readout","confidence","fusion")
REGISTRY = defaultdict(dict)


def register(stage, name):
    if stage not in STAGES or not name:
        raise ValueError(f"Unknown stage or empty name: {stage}/{name}")
    def wrap(fn):
        if name in REGISTRY[stage]:
            raise ValueError(f"Duplicate: {stage}/{name}")
        REGISTRY[stage][name] = fn
        return fn
    return wrap


def resolve(stage, name):
    if stage not in STAGES or name not in REGISTRY[stage]:
        raise ValueError(f"Unknown module {stage}/{name}")
    return REGISTRY[stage][name]
