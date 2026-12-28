"""Explicit registration for trusted Python plugins."""

from collections import defaultdict

_COMPONENTS = defaultdict(dict)
_CONTRACTS = {}
KINDS = frozenset({
    "model", "feature", "hypothesis", "volume", "matching", "aggregation", "regularizer",
    "regression", "confidence", "loss", "fusion", "evaluator",
})


def register(kind, name, *, contract=None):
    if kind not in KINDS or not isinstance(name, str) or not name:
        raise ValueError(f"Invalid registry key {kind}/{name}")

    def decorate(factory):
        if name in _COMPONENTS[kind]:
            raise ValueError(f"Duplicate component {kind}/{name}")
        _COMPONENTS[kind][name] = factory
        if contract is not None:
            _CONTRACTS[kind,name] = contract
        return factory

    return decorate


def resolve(kind, name):
    try:
        return _COMPONENTS[kind][name]
    except KeyError as exc:
        raise ValueError(f"Unknown component {kind}/{name}") from exc


def component_contract(kind, name):
    """Require an explicit compatibility declaration for composed components."""
    resolve(kind, name)
    try:
        return _CONTRACTS[kind,name]
    except KeyError as exc:
        raise ValueError(f"Missing compatibility contract for {kind}/{name}") from exc
