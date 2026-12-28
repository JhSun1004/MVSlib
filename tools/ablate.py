"""Retrain controlled model-component arms and report paired 3D deltas."""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from mvslib.benchmark import digest, read_cloud, save_json
from mvslib.neural.config import load_config, model_spec
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.engine import FROZEN_COMPONENTS, fuse, infer, train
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


def _factorial_arms(factors):
    """Generate a full 2×2 with base settings as level zero for each factor."""
    if (not isinstance(factors,dict) or len(factors) != 2
            or any(not name.isidentifier() or name == "baseline" for name in factors)):
        raise ValueError("Expected two distinct named factors, neither named baseline")
    (left,a),(right,b) = factors.items()
    combined = f"{left}__{right}"
    if (not isinstance(a,dict) or not isinstance(b,dict) or not a or not b
            or set(a) & set(b) or (set(a) | set(b)) - _COMPONENTS):
        raise ValueError("Factors must contain disjoint registered component overrides")
    return {"baseline": {},left: a,right: b,combined: {**a,**b}}


def _factorial_effects(records, names):
    baseline, left, right, both = (records[name] for name in names)
    def contrast(values):
        zero, a, b, ab = values
        return {"factor_a_at_b0":a-zero,"factor_b_at_a0":b-zero,"interaction":ab-a-b+zero}

    cells = (baseline,left,right,both)
    effects = {metric:contrast([cell["point_metrics"][metric] for cell in cells])
               for metric in ("accuracy_mm","completeness_mm","overall_mm")}
    depth = [None if cell["depth"] is None else cell["depth"]["depth_mae_mm"] for cell in cells]
    if all(value is not None for value in depth):
        effects["depth_mae_mm"] = contrast(depth)
    return effects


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
    p.add_argument("--train-scene",type=Path,action="append")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--sha256",help="Expected checkpoint SHA-256 in frozen mode")
    p.add_argument("--depth-labels",action="store_true",help="Score depth labels in frozen mode")
    p.add_argument("--max-warp-cells",type=int,help="Per-arm nominal reference-to-source hypothesis budget")
    p.add_argument("--score-scene",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--plugin",action="append",default=[])
    p.add_argument("--plugin-lock",type=Path)
    p.add_argument("--deterministic",action="store_true")
    args = p.parse_args()
    frozen = args.checkpoint is not None
    if frozen:
        if args.train_scene or not args.sha256 or args.max_warp_cells is None or digest(args.checkpoint)!=args.sha256:
            p.error("Frozen mode requires one verified --checkpoint/--sha256 and --max-warp-cells without training")
    elif not args.train_scene or args.sha256 or args.max_warp_cells is not None or args.depth_labels:
        p.error("Supply --train-scene for retraining or explicit frozen-mode parameters")
    if args.deterministic:
        if args.device=="cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8",":16:8"):
            p.error("Deterministic CUDA needs CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    import yaml
    matrix = yaml.safe_load(args.matrix.read_text())
    base = declare_plugins(load_config(args.matrix.parent/matrix["base"]),load_plugins(args.plugin,lock=args.plugin_lock))
    base.setdefault("seed",0)
    factorial = "factors" in matrix
    if factorial and ("arms" in matrix or "baseline" in matrix):
        raise ValueError("A factorial manifest derives its own arms and baseline")
    arms = _factorial_arms(matrix["factors"]) if factorial else matrix["arms"]
    configs = dict(_settings(base,arms))
    baseline_name = "baseline" if factorial else matrix["baseline"]
    if baseline_name not in configs:
        raise ValueError("Unknown baseline arm")
    if args.score_scene.resolve() in {path.resolve() for path in (args.train_scene or ())}:
        raise ValueError("Use a separately rendered or acquired scoring scene")
    if frozen and any(set(changes)-set(FROZEN_COMPONENTS) for changes in arms.values()):
        raise ValueError("Frozen mode accepts only registered parameter-free component interventions")
    counts = _preflight(configs,baseline_name,matrix.get("parameter_tolerance"))
    reference = read_cloud(args.reference)
    labels = CalibratedScene(args.score_scene,supervised=(not frozen or args.depth_labels),**base.get("data",{}))
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"configs.json",configs)
    records = {}
    fixed_inputs = None
    clouds = {}
    for name,config in configs.items():
        path = args.out/name
        path.mkdir()
        if frozen:
            seed=base["seed"]
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            weights=args.checkpoint
            training=None
            shared=base
            prediction=infer(shared,args.score_scene,path/"prediction",weights,device=args.device,
                             frozen_overrides=arms[name],max_warp_cells=args.max_warp_cells)
            if prediction["checkpoint_sha256"] != args.sha256 or prediction["parameters"] != counts[name]:
                raise ValueError(f"Checkpoint or architecture changed for {name}")
            inputs=[json.loads((path/"prediction/inputs.json").read_text()),prediction["nominal_warp_cells"]]
        else:
            weights=path/"train/model.ckpt"
            shared=config
            training=train(config,args.train_scene,path/"train",device=args.device)
            prediction=infer(config,args.score_scene,path/"prediction",weights,device=args.device)
            inputs=[json.loads(p.read_text()) for p in (path/"train/inputs.json",path/"prediction/inputs.json")]
            if training["parameters"]!=counts[name]:
                raise ValueError(f"Parameter count changed for {name}")
        if fixed_inputs is None:
            fixed_inputs=inputs
        if inputs!=fixed_inputs:
            raise ValueError(f"Input manifests or nominal budget changed for {name}")
        fusion=fuse(shared,args.score_scene,path/"prediction",path/"fusion")
        clouds[name]=read_cloud(path/"fusion/cloud.ply")
        records[name]=dict(training=training,prediction=prediction,fusion=fusion,
                           depth=depth_metrics(labels,path/"prediction") if labels.supervised else None)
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
    report = dict(
        protocol="common_fusion_engineering",baseline=baseline_name,
        design="fixed_checkpoint_intervention" if frozen else "matched_retraining",
        checkpoint_sha256=args.sha256,deterministic=torch.are_deterministic_algorithms_enabled(),
        reference_sha256=digest(args.reference),seed=base["seed"],
        parameter_tolerance=matrix.get("parameter_tolerance"),parameters=counts, input_manifests=fixed_inputs,arms=records,
    )
    if factorial:
        report["factorial"] = dict(order=list(arms), effects=_factorial_effects(records, arms))
    save_json(args.out/"ablation.json",report)
    with (args.out/"paired.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"arms":list(records),"baseline":baseline_name,"protocol":"common_fusion_engineering"}))


if __name__ == "__main__":
    main()
