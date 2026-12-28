"""Optional PyTorch research API with a CPU-only DTU scoring entry point."""

from importlib import import_module

_EXPORTS = {
    "MVSBatch": "contracts",
    "Prediction": "contracts",
    "StagePrediction": "contracts",
    "collate_mvs": "contracts",
    "register": "registry",
    "resolve": "registry",
    "build_model": "models",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
