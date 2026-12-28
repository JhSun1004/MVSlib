"""Execute the native MVSlib GPU acceptance on one prepared TRAIN scene."""

import argparse
from pathlib import Path

import numpy as np
import torch

from mvslib.benchmark import digest, read_cloud, save_json
from mvslib.neural.config import load_config
from mvslib.neural.datasets import CalibratedScene, fusion_views_mm
from mvslib.neural.engine import fuse, infer, train
from mvslib.neural.evaluation import depth_metrics, point_metrics
from mvslib.scene import backproject

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--reference-id",type=int,required=True)
    parser.add_argument("--first-steps",type=int,default=20)
    parser.add_argument("--steps",type=int,default=80)
    parser.add_argument("--cas-author-checkpoint",type=Path)
    parser.add_argument("--amp",action="store_true",help="Use CUDA FP16 autocast for the native training controls")
    args = parser.parse_args()
    if not 0 < args.first_steps < args.steps <= 120:
        parser.error("Use a bounded training schedule with a positive resume interval")
    if args.amp and args.device != "cuda":
        parser.error("--amp requires CUDA")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    device = torch.device(args.device)
    probe = (torch.arange(64,device=device).float().sum()).cpu().item()
    if probe != 2016.:
        raise RuntimeError("Tensor synchronization probe failed")
    gpu = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    record = dict(
        state="RUNNING",protocol="calibrated_train_engineering",torch=str(torch.__version__),
        device=str(device),amp_training=args.amp,cuda_version=torch.version.cuda,gpu_name=gpu.name if gpu else None,
        gpu_memory_bytes=gpu.total_memory if gpu else None,arms={},
    )
    save_json(args.out/"STATUS.json",record)
    base = dict(sources=2)
    scene = CalibratedScene(args.scene,supervised=True,**base)
    gt,valid = scene.target(args.reference_id)
    world = backproject(fusion_views_mm(scene)[args.reference_id],gt[0].numpy()*1000)
    queries = world[valid[0].numpy()]
    if not len(queries):
        raise ValueError("Fixed reference camera has no valid label pixels")
    np.save(args.out/"reference.npy",queries)
    record.update(ref=args.reference_id,queries=len(queries),reference_sha256=digest(args.out/"reference.npy"))
    baseline = None
    try:
        for name in ("mvsnet","casmvsnet"):
            config = load_config(ROOT/f"configs/experiments/{name}_fixture.yaml")
            config["data"] = base
            config["training"].update(steps=args.first_steps,capture_step_stats=True,amp=args.amp)
            # Keep inference and fusion settings identical across both native arms.
            config["fusion"] = dict(votes=1,z_threshold=12,pixel_threshold=1)
            initial = args.out/name/"start"
            final = args.out/name/"resume"
            first = train(config,[args.scene],initial,device=args.device)
            config["training"]["steps"] = args.steps
            continuation = train(config,[args.scene],final,device=args.device,resume=initial/"model.ckpt")
            maps = args.out/name/"prediction"
            cloud = args.out/name/"fusion"
            prediction = infer(config,args.scene,maps,final/"model.ckpt",device=args.device)
            reconstruction = fuse(config,args.scene,maps,cloud)
            xyz = read_cloud(cloud/"cloud.ply")
            if baseline is None:
                baseline = xyz
            record["arms"][name] = dict(
                start=first,resume=continuation,prediction=prediction,fusion=reconstruction,
                depth=depth_metrics(scene,maps),cloud=point_metrics(xyz,queries,baseline=baseline),
            )
            save_json(args.out/"STATUS.json",record)
        if args.cas_author_checkpoint is not None:
            config = load_config(ROOT/"configs/models/casmvsnet_author.yaml")
            config["data"] = base
            config["fusion"] = dict(votes=1,z_threshold=12,pixel_threshold=1)
            maps = args.out/"casmvsnet_author/prediction"
            cloud = args.out/"casmvsnet_author/fusion"
            prediction = infer(config,args.scene,maps,args.cas_author_checkpoint,device=args.device)
            reconstruction = fuse(config,args.scene,maps,cloud)
            record["arms"]["casmvsnet_author"] = dict(
                prediction=prediction,fusion=reconstruction,depth=depth_metrics(scene,maps),
                cloud=point_metrics(read_cloud(cloud/"cloud.ply"),queries,baseline=baseline),
            )
        record["state"] = "ARTIFACTS_WRITTEN"
    except Exception as exc:
        record.update(state="FAILED",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(args.out/"STATUS.json",record)


if __name__ == "__main__":
    main()
