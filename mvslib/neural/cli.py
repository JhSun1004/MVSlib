"""Experiment entry points for the optional PyTorch framework."""

import argparse
import json
from pathlib import Path

import torch

from ..benchmark import digest, read_cloud, save_json
from .config import load_config
from .datasets import CalibratedScene
from .engine import fuse, infer, train
from .evaluation import depth_metrics, point_metrics

COMMANDS = ("train","infer","reconstruct","fuse","evaluate","benchmark")


def reconstruct(config, root, out, checkpoint, device):
    out.mkdir(parents=True,exist_ok=False)
    prediction = infer(config,root,out/"prediction",checkpoint,device=device)
    fusion = fuse(config,root,out/"prediction",out/"fusion")
    report = {"prediction": prediction,"fusion": fusion}
    save_json(out/"run.json",report)
    return report


def _evaluate(args):
    if args.predictions:
        if not args.scene or not args.config or any((args.cloud,args.reference,args.baseline)):
            raise ValueError("Depth evaluation needs --predictions, --scene and --config")
        config = load_config(args.config)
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
        config = load_config(configs[name])
        if config["model"] != name:
            raise ValueError(f"Benchmark config model mismatch for {name}")
        config.setdefault("data",{})["dataset"] = args.dataset
        experiment[name] = config
    identities = [(c.get("data",{}),c.get("fusion",{})) for c in experiment.values()]
    if any(identity != identities[0] for identity in identities):
        raise ValueError("Match protocol, preprocessing, view budget and common fusion settings")
    reference = read_cloud(args.reference) if args.reference else None
    args.out.mkdir(parents=True,exist_ok=False)
    baseline = None
    results = {}
    for name, config in experiment.items():
        run = reconstruct(config,args.scene,args.out/name,checkpoints[name],args.device)
        if reference is not None:
            cloud = read_cloud(args.out/name/"fusion/cloud.ply")
            if baseline is None:
                baseline = cloud
            run["evaluation"] = point_metrics(cloud,reference,baseline=baseline,thresholds_mm=args.thresholds_mm)
        results[name] = run
    report = dict(
        protocol="common_fusion_engineering",baseline=args.models[0],runs=results,
        reference_sha256=digest(args.reference) if args.reference else None,
    )
    save_json(args.out/"benchmark.json",report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mvslib-torch")
    parser.add_argument("--threads",type=int,default=0,help="Override PyTorch intra-op threads")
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
            if name in ("infer","reconstruct"):
                command.add_argument("--checkpoint",type=Path,required=True)
            if name == "fuse":
                command.add_argument("--predictions",type=Path,required=True)
            if name == "train":
                command.add_argument("--resume",type=Path)
                command.add_argument("--tensorboard",action="store_true")
            if name == "benchmark":
                command.add_argument("--dataset",required=True,choices=("calibrated","dtu"))
                command.add_argument("--models",nargs="+",required=True)
                command.add_argument("--configs",nargs="+",required=True,metavar="NAME=PATH")
                command.add_argument("--checkpoints",nargs="+",required=True,metavar="NAME=PATH")
                command.add_argument("--reference",type=Path)
        if name in ("evaluate","benchmark"):
            command.add_argument("--thresholds-mm",nargs="+",type=float,default=(.5,1,2,4))
    args = parser.parse_args(argv)
    if args.threads < 0:
        parser.error("--threads must be nonnegative")
    if args.threads:
        torch.set_num_threads(args.threads)
    command = args.command
    if command == "evaluate":
        report = _evaluate(args)
    elif command == "benchmark":
        report = _benchmark(args)
    else:
        config = load_config(args.config)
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
            report = infer(config,args.scene,args.out,args.checkpoint,device=args.device)
        elif command == "fuse":
            report = fuse(config,args.scene,args.predictions,args.out)
        else:
            report = reconstruct(config,args.scene,args.out,args.checkpoint,args.device)
    print(json.dumps(report,indent=2,allow_nan=False))


def tool_main(command):
    import sys

    # Keep the global PyTorch threads option available via both CLI entry points.
    argv = sys.argv[1:]
    if "--threads" in argv:
        index = argv.index("--threads")
        main([*argv[index:index+2],command,*argv[:index],*argv[index+2:]])
    else:
        main([command,*argv])


if __name__ == "__main__":
    main()
