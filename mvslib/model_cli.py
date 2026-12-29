"""Dispatch catalogued methods to native engines or isolated author adapters."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .algorithms import directory, execution_paths, status


COMMANDS = {"list-models", "train", "predict", "reconstruct", "benchmark"}


def _plugin_selected(argv):
    return any(arg == "--plugin" or arg.startswith("--plugin=") for arg in argv)


def _native(args, *, expected_model=None):
    try:
        from .neural import cli
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "yaml"}:
            raise
        raise SystemExit("Install the optional PyTorch dependencies with pip install '.[torch]'.") from exc
    cli.tool_main(args[0], args[1:], expected_model=expected_model)


def _external(parser, path, argv, *, reconstruct):
    parser.add_argument("--adapter-root", required=True, type=Path, help="Trusted MVSlib source checkout")
    parser.add_argument("--runtime-python", default=sys.executable, help="Author adapter interpreter")
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args, adapter_args = parser.parse_known_args(argv)
    root = args.adapter_root.resolve()
    entry = root/path["entry"]
    if not entry.is_file() or not (root/"mvslib"/"__init__.py").is_file():
        parser.error("The nominated MVSlib checkout does not contain this adapter")
    env = {**os.environ, "PYTHONPATH":os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))}
    common_fusion = reconstruct and not path.get("standalone") and "--preflight" not in adapter_args
    predicted = args.out/"prediction" if common_fusion else args.out
    identity = ["--model",path["adapter_model"]] if "adapter_model" in path else []
    if common_fusion and any(flag.split("=")[0] == "--only-refs" for flag in adapter_args):
        parser.error("External reconstruction needs predictions for every reference")
    subprocess.run(
        [args.runtime_python,"-B",str(entry),*identity,"--scene",str(args.scene),"--out",str(predicted),*adapter_args],
        env=env, check=True,
    )
    if common_fusion:
        subprocess.run(
            [args.runtime_python,"-B",str(root/"tools/fuse.py"),"--config",str(predicted/"config.json"),
             "--scene",str(args.scene),"--predictions",str(predicted),"--out",str(args.out/"fusion")],
            env=env, check=True,
        )


def main(command, argv):
    data = directory()
    paths = execution_paths(data)
    parser = argparse.ArgumentParser(prog=f"mvslib {command}", allow_abbrev=False)
    if command == "list-models":
        parser.add_argument("--all", action="store_true", help="Include source-analysis and literature records")
        include_all = parser.parse_args(argv).all
        result = [
            dict(name=m["name"],status=status(m),paths=m["paths"])
            for m in data["methods"] if include_all or m["paths"]
        ]
        print(json.dumps(result, indent=2))
        return
    if command == "benchmark":
        parser.add_argument("--models", nargs="+", required=True)
        parser.add_argument("--manifest", type=Path, help="Score sealed native or external clouds")
        args, remaining = parser.parse_known_args(argv)
        if len(args.models) != len(set(args.models)):
            parser.error("Benchmark models must be unique")
        if args.manifest:
            from .bench_manifest import main as manifest_main
            manifest_main([str(args.manifest), *remaining], expected_arms=args.models)
            return
        for name in args.models:
            if ((name not in paths and not _plugin_selected(remaining))
                    or (name in paths and "benchmark" not in paths[name][1]["commands"])):
                parser.error(f"{name} requires a sealed --manifest or a supported native benchmark model")
        _native(["benchmark","--models",*args.models,*remaining])
        return
    parser.add_argument("--model", required=True, help="A model ID from list-models or an explicitly registered native plugin")
    model_args, remaining = parser.parse_known_args(argv)
    if model_args.model not in paths:
        if not _plugin_selected(remaining):
            parser.error(f"Unknown model {model_args.model}. Use list-models or explicitly load a native plugin.")
        _native(["infer" if command=="predict" else command,*remaining], expected_model=model_args.model)
        return
    _, path = paths[model_args.model]
    if command not in path["commands"]:
        parser.error(f"{model_args.model} has no verified {command} route")
    if path["kind"] == "native":
        _native(["infer" if command=="predict" else command,*remaining], expected_model=model_args.model)
    else:
        _external(parser, path, argv, reconstruct=command=="reconstruct")
