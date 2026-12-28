"""Safely load resolved YAML/JSON experiment configuration."""

from pathlib import Path

import yaml


def _merge(base, overrides):
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value,dict) and isinstance(merged.get(key),dict):
            merged[key] = _merge(merged[key],value)
        else:
            merged[key] = value
    return merged


def load_config(path, active=()):
    path = Path(path).resolve()
    if path in active:
        raise ValueError("Cyclic experiment config inheritance")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config,dict) or any(not isinstance(k,str) for k in config):
        raise ValueError("Config must be a mapping with string keys")
    parents = config.pop("extends",[])
    if isinstance(parents,str):
        parents = [parents]
    if not isinstance(parents,list) or any(not isinstance(p,str) for p in parents):
        raise ValueError("extends must specify a config path or list of config paths")
    merged = {}
    for parent in parents:
        merged = _merge(merged,load_config(path.parent/parent,(*active,path)))
    return _merge(merged,config)


def model_spec(config):
    allowed = {
        "feature","hypothesis","volume","matching","aggregation","regularizer","regression","confidence",
    }
    extra = set(config) - (allowed | {"model","model_options","data","training","fusion","seed","plugin_sources"})
    if extra:
        raise ValueError(f"Unknown config keys {sorted(extra)}")
    name = config["model"]
    if not isinstance(name,str):
        raise ValueError("model must name a registered model")
    options = dict(config.get("model_options",{}))
    for key in allowed & config.keys():
        if key in options:
            raise ValueError(f"Define {key} once")
        options[key] = config[key]
    return name, options
