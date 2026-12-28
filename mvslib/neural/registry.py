"""Explicit registration for trusted Python plugins."""

from collections import defaultdict

_COMPONENTS = defaultdict(dict)
KINDS = frozenset({
    "model", "feature", "hypothesis", "matching", "aggregation", "regularizer",
    "regression", "confidence", "loss",
})


def register(kind, name):
    if kind not in KINDS or not isinstance(name, str) or not name:
        raise ValueError(f"Invalid registry key {kind}/{name}")

    def decorate(factory):
        if name in _COMPONENTS[kind]:
            raise ValueError(f"Duplicate component {kind}/{name}")
        _COMPONENTS[kind][name] = factory
        return factory

    return decorate


def resolve(kind, name):
    try:
        return _COMPONENTS[kind][name]
    except KeyError as exc:
        raise ValueError(f"Unknown component {kind}/{name}") from exc
