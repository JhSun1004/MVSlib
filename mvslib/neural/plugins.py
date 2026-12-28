"""Opt-in loading of explicitly named, trusted external modules."""

import hashlib
import json
import sys
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path

from ..benchmark import digest

_ACTIVE_LOCKS = {}


def _origins(name):
    """Resolve normal file/namespace packages without importing parent packages."""
    search=None
    paths=[]
    parts=name.split(".")
    for i in range(len(parts)):
        package=".".join(parts[:i+1])
        spec=PathFinder.find_spec(package,search)
        if spec is None:
            raise ValueError(f"Could not resolve locked plugin module {package}")
        if spec.origin is not None:
            paths.append(Path(spec.origin).resolve())
        search=spec.submodule_search_locations
        if i+1<len(parts) and search is None:
            raise ValueError(f"Plugin parent is not a package: {package}")
        if package in sys.modules and getattr(sys.modules[package],"__spec__",None) != spec:
            live=getattr(sys.modules[package],"__file__",None)
            if spec.origin is not None and (live is None or Path(live).resolve()!=Path(spec.origin).resolve()):
                raise ValueError(f"Previously imported plugin resolves differently: {package}")
    if spec.origin is None:
        raise ValueError(f"Plugin registration requires an ordinary source module: {name}")
    return paths


def _locked(names, lock):
    path=Path(lock)
    raw=json.loads(path.read_text())
    if raw.get("schema")!=1 or not isinstance(raw.get("modules"),dict) or set(raw["modules"])!=set(names):
        raise ValueError("Plugin lock must explicitly cover exactly the selected --plugin modules")
    identities={}
    entries={}
    for name in names:
        row=raw["modules"][name]
        root=(path.parent/row["root"]).resolve()
        files=row["files"]
        if not isinstance(files,dict) or not files:
            raise ValueError(f"Plugin lock has no source files: {name}")
        checked=set()
        normalized={}
        for relative,expected in files.items():
            child=Path(relative)
            source=(root/child).resolve()
            if child.is_absolute() or ".." in child.parts or not source.is_relative_to(root):
                raise ValueError(f"Plugin lock path escapes its root: {name}")
            if not source.is_file() or digest(source)!=expected:
                raise ValueError(f"Plugin lock source differs: {name}/{relative}")
            if source in checked:
                raise ValueError(f"Plugin lock aliases the same file: {name}/{relative}")
            checked.add(source)
            normalized[child.as_posix()]=expected
        origins=_origins(name)
        if set(origins)-checked:
            raise ValueError(f"Plugin lock must cover source files of {name} and its import parents")
        entries[name]=origins[-1]
        identities[name]=dict(
            lock_sha256=hashlib.sha256(json.dumps(normalized,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
            files=len(checked),
        )
        if name in sys.modules and _ACTIVE_LOCKS.get(name)!=identities[name]:
            raise ValueError(f"Start a fresh process for a changed or previously unlocked plugin: {name}")
    return identities,entries


def load_plugins(names, *, lock=None):
    names=tuple(names)
    if len(names)!=len(set(names)) or any(not all(part.isidentifier() for part in name.split(".")) for name in names):
        raise ValueError("Expected unique importable plugin module names")
    if lock is not None and not names:
        raise ValueError("--plugin-lock requires explicit --plugin selections")
    manifest,entries=_locked(names,lock) if lock is not None else ({},{})
    for name in names:
        module=import_module(name)
        origin=getattr(module,"__file__",None)
        if not origin or not Path(origin).is_file():
            raise ValueError(f"Plugin registration module needs a readable file: {name}")
        if lock is None:
            manifest[name]=digest(origin)
        elif Path(origin).resolve()!=entries[name]:
            raise ValueError(f"Plugin loader used a different registration source: {name}")
        else:
            _ACTIVE_LOCKS[name]=manifest[name]
    return manifest


def declare_plugins(config, manifest):
    if "plugin_sources" in config and config["plugin_sources"] != manifest:
        raise ValueError("Reproduce the recorded plugin modules with explicit --plugin arguments")
    return {**config,"plugin_sources":manifest} if manifest else config
