"""Experiment entry points for the optional PyTorch framework."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from ..benchmark import digest, read_cloud, save_json
from ..scene import UNIT_TO_METRES
from .config import load_config
from .datasets import CalibratedScene
from .engine import fuse, infer, train
from .evaluation import depth_metrics, point_metrics
from .plugins import declare_plugins, load_plugins

COMMANDS = ("train","infer","reconstruct","fuse","evaluate","benchmark")


def reconstruct(config, root, out, checkpoint, device, *, profile_flops=False):
    started = perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    prediction = infer(config,root,out/"prediction",checkpoint,device=device,profile_flops=profile_flops)
    fusion = fuse(config,root,out/"prediction",out/"fusion")
    report = {"prediction": prediction,"fusion": fusion,"scene_wall_s":perf_counter()-started}
    save_json(out/"run.json",report)
    return report


def _evaluate(args):
    if args.predictions:
        if not args.scene or not args.config or any((args.cloud,args.reference,args.baseline)):
            raise ValueError("Depth evaluation needs --predictions, --scene and --config")
        config = declare_plugins(load_config(args.config),args.plugin_sources)
        scene = CalibratedScene(args.scene,supervised=True,**config.get("data",{}))
        expected = json.loads((args.predictions/"inputs.json").read_text())
        actual = {key:value for key,value in scene.inputs.items()
                  if not key.startswith(("labels/","masks/"))}
        previous_data = json.loads((args.predictions/"config.json").read_text()).get("data",{})
        if expected != actual or previous_data != config.get("data",{}):
            raise ValueError("Prediction provenance differs from the scoring scene")
        report = depth_metrics(scene,args.predictions)
    else:
        if not args.cloud or not args.reference:
            raise ValueError("Point evaluation needs --cloud and --reference")
        report = point_metrics(
            read_cloud(args.cloud),read_cloud(args.reference),unit=args.unit,
            thresholds_mm=args.thresholds_mm,baseline=read_cloud(args.baseline) if args.baseline else None,
        )
        report["reference_sha256"] = digest(args.reference)
    if args.out:
        with args.out.open("x") as report_file:
            json.dump(report,report_file,indent=2,allow_nan=False)
            report_file.write("\n")
    return report


def _benchmark(args):
    if len(args.models) != len(set(args.models)):
        raise ValueError("Benchmark model names must be unique")
    def specs(values):
        pairs = dict(s.split("=",1) for s in values)
        if len(pairs) != len(values) or set(pairs) != set(args.models):
            raise ValueError("Supply one NAME=PATH per model")
        return pairs
    configs, checkpoints = specs(args.configs), specs(args.checkpoints)
    experiment = {}
    for name in args.models:
        if not name.isidentifier():
            raise ValueError("Benchmark model names must be identifiers")
        config = declare_plugins(load_config(configs[name]),args.plugin_sources)
        if config["model"] != name:
            raise ValueError(f"Benchmark config model mismatch for {name}")
        config.setdefault("data",{})["dataset"] = args.dataset
        experiment[name] = config
    identities = [(c.get("data",{}),c.get("fusion",{})) for c in experiment.values()]
    if any(identity != identities[0] for identity in identities):
        raise ValueError("Match protocol, preprocessing, view budget and common fusion settings")
    reference = read_cloud(args.reference)*UNIT_TO_METRES[args.reference_unit]*1000 if args.reference else None
    args.out.mkdir(parents=True,exist_ok=False)
    baseline = None
    results = {}
    for name, config in experiment.items():
        run = reconstruct(config,args.scene,args.out/name,checkpoints[name],args.device,profile_flops=args.profile_flops)
        if reference is not None:
            cloud = read_cloud(args.out/name/"fusion/cloud.ply")
            if baseline is None:
                baseline = cloud
            run["evaluation"] = point_metrics(cloud,reference,baseline=baseline,thresholds_mm=args.thresholds_mm)
        results[name] = run
    report = dict(
        protocol="common_fusion_engineering",baseline=args.models[0],runs=results,
        reference_sha256=digest(args.reference) if args.reference else None,
        reference_input_unit=args.reference_unit if args.reference else None,
    )
    save_json(args.out/"benchmark.json",report)
    return report


def main(argv=None, *, expected_model=None):
    parser = argparse.ArgumentParser(prog="mvslib-torch")
    parser.add_argument("--threads",type=int,default=0,help="Override PyTorch intra-op threads")
    parser.add_argument("--plugin",action="append",default=[],help="Import a trusted installed registration module")
    parser.add_argument("--plugin-lock",type=Path)
    sub = parser.add_subparsers(dest="command",required=True)
    for name in COMMANDS:
        command = sub.add_parser(name)
        if name == "evaluate":
            for flag in ("cloud","reference","baseline","predictions","scene","config","out"):
                command.add_argument("--"+flag,type=Path)
            command.add_argument("--unit",default="mm",choices=("mm","cm","m"))
        else:
            command.add_argument("--scene",type=Path,required=True,
                                 action="append" if name == "train" else "store")
            command.add_argument("--out",type=Path,required=True)
            if name != "benchmark":
                command.add_argument("--config",type=Path,required=True)
            if name != "fuse":
                command.add_argument("--device",default="cpu")
            if name in ("infer","reconstruct","benchmark"):
                command.add_argument("--profile-flops",action="store_true")
            if name in ("infer","reconstruct"):
                command.add_argument("--checkpoint",type=Path,required=True)
            if name == "fuse":
                command.add_argument("--predictions",type=Path,required=True)
            if name == "train":
                command.add_argument("--resume",type=Path)
                command.add_argument("--tensorboard",action="store_true")
            if name == "benchmark":
                command.add_argument("--dataset",required=True,choices=("calibrated","dtu","eth3d","tanks-and-temples","industrial","blendedmvs","scannet","d405"))
                command.add_argument("--models",nargs="+",required=True)
                command.add_argument("--configs",nargs="+",required=True,metavar="NAME=PATH")
                command.add_argument("--checkpoints",nargs="+",required=True,metavar="NAME=PATH")
                command.add_argument("--reference",type=Path)
                command.add_argument("--reference-unit",choices=("mm","cm","m"),default="mm")
        if name in ("evaluate","benchmark"):
            command.add_argument("--thresholds-mm",nargs="+",type=float,default=(.5,1,2,4))
    args = parser.parse_args(argv)
    if args.threads < 0:
        parser.error("--threads must be nonnegative")
    if args.threads:
        torch.set_num_threads(args.threads)
    args.plugin_sources = load_plugins(args.plugin,lock=args.plugin_lock)
    command = args.command
    if command == "evaluate":
        report = _evaluate(args)
    elif command == "benchmark":
        report = _benchmark(args)
    else:
        config = declare_plugins(load_config(args.config),args.plugin_sources)
        if expected_model is not None and config.get("model") != expected_model:
            parser.error("Selected --model differs from the resolved configuration")
        if command == "train":
            from contextlib import ExitStack

            with ExitStack() as stack:
                event_sink = None
                if args.tensorboard:
                    try:
                        from torch.utils.tensorboard import SummaryWriter
                    except ImportError as exc:
                        raise RuntimeError("Install the logging extra for TensorBoard") from exc
                    writer = None

                    def event_sink(row):
                        nonlocal writer
                        if writer is None:
                            writer = stack.enter_context(SummaryWriter(str(args.out/"tensorboard")))
                        for key in ("loss_m","depth_mae_mm","valid_pixels"):
                            writer.add_scalar(f"training/{key}",row[key],row["step"])
                report = train(config,args.scene,args.out,device=args.device,resume=args.resume,event_sink=event_sink)
        elif command == "infer":
            report = infer(config,args.scene,args.out,args.checkpoint,device=args.device,profile_flops=args.profile_flops)
        elif command == "fuse":
            report = fuse(config,args.scene,args.predictions,args.out)
        else:
            report = reconstruct(config,args.scene,args.out,args.checkpoint,args.device,profile_flops=args.profile_flops)
    print(json.dumps(report,indent=2,allow_nan=False))


def tool_main(command, argv=None, *, expected_model=None):
    import sys

    globals_parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    globals_parser.add_argument("--threads")
    globals_parser.add_argument("--plugin",action="append",default=[])
    globals_parser.add_argument("--plugin-lock")
    options, argv = globals_parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    prefix = ["--threads",options.threads] if options.threads is not None else []
    for plugin in options.plugin:
        prefix.extend(("--plugin",plugin))
    if options.plugin_lock is not None:
        prefix.extend(("--plugin-lock",options.plugin_lock))
    main([*prefix,command,*argv], expected_model=expected_model)


if __name__ == "__main__":
    main()
