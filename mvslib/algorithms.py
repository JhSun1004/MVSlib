"""Model and evidence directory, available without importing PyTorch."""

import json
from pathlib import Path


def directory():
    return json.loads(Path(__file__).with_name("algorithms.json").read_text(encoding="utf-8"))


def execution_paths(data):
    return {path["id"]: (method, path) for method in data["methods"] for path in method["paths"]}


def status(method):
    if method.get("design_reference"):
        return "Design reference"
    if method["paths"]:
        return "Verified runtime" if max(p["level"] for p in method["paths"]) >= 3 else "Adapter route"
    return "Source analysis" if method["source_files"] else "Indexed"
