"""Retrain controlled model-component arms and report paired 3D deltas."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from mvslib.benchmark import digest, read_cloud, save_json
from mvslib.neural.config import load_config, model_spec
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.engine import fuse, infer, train
from mvslib.neural.evaluation import depth_metrics, point_metrics
from mvslib.neural.models import build_model
from mvslib.neural.plugins import declare_plugins, load_plugins

_COMPONENTS = {"feature","hypothesis","volume","matching","aggregation","regularizer","regression","confidence"}
_CAPACITY = {"width","regularizer_width","regularizer_levels","groups"}


def _settings(base, arms):
    if not isinstance(arms,dict) or not arms or any(not name.isidentifier() for name in arms):
        raise ValueError("Expected named component arms")
    for name, components in arms.items():
        if not isinstance(components,dict) or set(components)-(_COMPONENTS | {"capacity"}):
            raise ValueError(f"Arm {name} may only change registered components and declared capacity")
        capacity = components.get("capacity",{})
        if not isinstance(capacity,dict) or set(capacity)-_CAPACITY:
            raise ValueError(f"Unsupported parameter-matching knobs in {name}")
        options={**base.get("model_options",{}),**capacity}
        changes={k:v for k,v in components.items() if k != "capacity"}
        for component in changes:
            options.pop(component,None)
        yield name,{**base,**changes,"model_options":options}


def _preflight(configs, baseline, tolerance):
    if tolerance is not None and (
        type(tolerance) not in (int,float) or not np.isfinite(tolerance) or not 0<=tolerance<=1
    ):
        raise ValueError("parameter_tolerance must be a fraction between zero and one")
    counts={}
    for label,config in configs.items():
        model,kw=model_spec(config)
        graph=build_model(model,**kw)
        counts[label]=sum(p.numel() for p in graph.parameters())
    denom=max(1,counts[baseline])
    if tolerance is not None and any(abs(n-counts[baseline])/denom>tolerance for n in counts.values()):
        raise ValueError(f"Parameter match failed before training: {counts}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",type=Path,required=True)
    p.add_argument("--train-scene",type=Path,action="append",required=True)
    p.add_argument("--score-scene",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--plugin",action="append",default=[])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    import yaml
    matrix = yaml.safe_load(args.matrix.read_text())
    base = declare_plugins(load_config(args.matrix.parent/matrix["base"]),load_plugins(args.plugin))
    base.setdefault("seed",0)
    configs = dict(_settings(base,matrix["arms"]))
    baseline_name = matrix["baseline"]
    if baseline_name not in configs:
        raise ValueError("Unknown baseline arm")
    if args.score_scene.resolve() in {path.resolve() for path in args.train_scene}:
        raise ValueError("Use a separately rendered or acquired scoring scene")
    counts = _preflight(configs,baseline_name,matrix.get("parameter_tolerance"))
    reference = read_cloud(args.reference)
    labels = CalibratedScene(args.score_scene,supervised=True,**base.get("data",{}))
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"configs.json",configs)
    records = {}
    fixed_inputs = None
    clouds = {}
    for name,config in configs.items():
        path = args.out/name
        path.mkdir()
        weights = path/"train/model.ckpt"
        training = train(config,args.train_scene,path/"train",device=args.device)
        prediction = infer(config,args.score_scene,path/"prediction",weights,device=args.device)
        inputs = [json.loads(p.read_text()) for p in (path/"train/inputs.json",path/"prediction/inputs.json")]
        if fixed_inputs is None:
            fixed_inputs = inputs
        if inputs != fixed_inputs or training["parameters"] != counts[name]:
            raise ValueError(f"Input byte manifests or parameter count changed for {name}")
        fusion = fuse(config,args.score_scene,path/"prediction",path/"fusion")
        clouds[name] = read_cloud(path/"fusion/cloud.ply")
        records[name] = dict(
            training=training,prediction=prediction,fusion=fusion,
            depth=depth_metrics(labels,path/"prediction"),
        )
    baseline = clouds[baseline_name]
    base_score = point_metrics(baseline,reference)
    rows = []
    for name,cloud in clouds.items():
        report = point_metrics(cloud,reference,baseline=baseline)
        records[name]["point_metrics"] = report
        with np.load(args.out/name/"prediction"/f"{labels.refs[0]:08d}.npz",allow_pickle=False) as maps:
            valid = maps["z_mm"] > 0
            records[name]["reference_mean_confidence"] = float(maps["confidence"][valid].mean()) if valid.any() else None
        for row,base_row in zip(report["thresholds"],base_score["thresholds"]):
            rows.append(dict(
                arm=name,parameters=counts[name],parameter_delta=counts[name]-counts[baseline_name],accuracy_mm=report["accuracy_mm"],completeness_mm=report["completeness_mm"],
                overall_mm=report["overall_mm"],overall_delta_mm=report["overall_mm"]-base_score["overall_mm"],
                f_delta=row["f"]-base_row["f"],**row,
            ))
    save_json(args.out/"ablation.json",dict(
        protocol="common_fusion_engineering",baseline=baseline_name,
        reference_sha256=digest(args.reference),seed=base["seed"],
        parameter_tolerance=matrix.get("parameter_tolerance"),parameters=counts, input_manifests=fixed_inputs,arms=records,
    ))
    with (args.out/"paired.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"arms":list(records),"baseline":baseline_name,"protocol":"common_fusion_engineering"}))


if __name__ == "__main__":
    main()
