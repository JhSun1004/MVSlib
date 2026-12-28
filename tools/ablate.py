"""Retrain controlled model-component arms and report paired 3D deltas."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from mvslib.benchmark import digest, read_cloud, save_json
from mvslib.neural.config import load_config
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.engine import fuse, infer, train
from mvslib.neural.evaluation import depth_metrics, point_metrics


def _settings(base, arms):
    if not isinstance(arms,dict) or not arms or any(not name.isidentifier() for name in arms):
        raise ValueError("Expected named component arms")
    for name,components in arms.items():
        if not isinstance(components,dict) or any(
            k not in {"feature","hypothesis","matching","aggregation","regularizer","regression","confidence"}
            for k in components
        ):
            raise ValueError(f"Arm {name} may only change registered components")
        yield name,{**base,**components}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",type=Path,required=True)
    p.add_argument("--train-scene",type=Path,action="append",required=True)
    p.add_argument("--score-scene",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    import yaml
    matrix = yaml.safe_load(args.matrix.read_text())
    base = load_config(args.matrix.parent/matrix["base"])
    configs = dict(_settings(base,matrix["arms"]))
    baseline_name = matrix["baseline"]
    if baseline_name not in configs:
        raise ValueError("Unknown baseline arm")
    if args.score_scene.resolve() in {path.resolve() for path in args.train_scene}:
        raise ValueError("Use a separately rendered or acquired scoring scene")
    reference = read_cloud(args.reference)
    labels = CalibratedScene(args.score_scene,supervised=True,**base.get("data",{}))
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"configs.json",configs)
    records = {}
    clouds = {}
    for name,config in configs.items():
        path = args.out/name
        path.mkdir()
        weights = path/"train/model.ckpt"
        training = train(config,args.train_scene,path/"train",device=args.device)
        prediction = infer(config,args.score_scene,path/"prediction",weights,device=args.device)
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
                arm=name,accuracy_mm=report["accuracy_mm"],completeness_mm=report["completeness_mm"],
                overall_mm=report["overall_mm"],overall_delta_mm=report["overall_mm"]-base_score["overall_mm"],
                f_delta=row["f"]-base_row["f"],**row,
            ))
    save_json(args.out/"ablation.json",dict(
        protocol="common_fusion_engineering",baseline=baseline_name,
        reference_sha256=digest(args.reference),arms=records,
    ))
    with (args.out/"paired.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"arms":list(records),"baseline":baseline_name,"protocol":"common_fusion_engineering"}))


if __name__ == "__main__":
    main()
