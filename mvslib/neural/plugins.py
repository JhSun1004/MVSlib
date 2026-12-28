"""Opt-in loading of explicitly named, trusted external modules."""

from importlib import import_module
from pathlib import Path

from ..benchmark import digest


def load_plugins(names):
    manifest = {}
    for name in names:
        if not all(part.isidentifier() for part in name.split(".")) or name in manifest:
            raise ValueError(f"Expected a unique importable module name: {name}")
        module = import_module(name)
        origin = getattr(module,"__file__",None)
        if not origin or not Path(origin).is_file():
            raise ValueError(f"Plugin registration module needs a readable file: {name}")
        manifest[name] = digest(origin)
    return manifest


def declare_plugins(config, manifest):
    if "plugin_sources" in config and config["plugin_sources"] != manifest:
        raise ValueError("Reproduce the recorded plugin modules with explicit --plugin arguments")
    return {**config,"plugin_sources":manifest} if manifest else config
