"""Run pinned PatchmatchNet or GeoMVSNet modules on calibrated scenes."""

import argparse
import importlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from mvslib.benchmark import digest, save_json
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.geometry import scale_intrinsics

PINS = {
    "patchmatchnet":"8dc6cb40bdb7053e856598b378425c76a9dcf5e0",
    "geomvsnet":"8ee8fd2cb06989f589e201cc9d15ad3189e4c563",
}


def _verify(repo,name):
    head = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head != PINS[name]:
        raise ValueError(f"Expected {name} commit {PINS[name]}")
    subprocess.run(["git","-C",str(repo),"diff","--quiet","HEAD","--","models"],check=True)


def _model(name):
    if name == "patchmatchnet":
        cls = importlib.import_module("models.net").PatchmatchNet
        return cls([.005,.0125,.025],[6,4,2],[1,2,2],[8,8,16],[0,8,16],[9,9,9])
    cls = importlib.import_module("models.geomvsnet").GeoMVSNet
    return cls(4,[8,8,4,4],[.5,.5,.5,1],8,8,[8,8,4,4])


def _forward(name,model,batch):
    rgb = list(batch.rgb.unbind(1))
    T = batch.world_to_camera.clone()
    T[:,:,:3,3] *= 1000.
    minimum, maximum = (batch.bounds * 1000).unbind(1)
    if name == "patchmatchnet":
        depth,conf,stages = model(rgb,batch.K.clone(),T,minimum,maximum)
        return depth[:,0],conf,{str(i):[list(d.shape) for d in values] for i,values in stages.items()}

    if any(size % 64 for size in batch.rgb.shape[-2:]):
        raise ValueError("Use RGB dimensions divisible by 64 for the four-level GeoMVSNet adapter")
    projections,intrinsics = {},{}
    for i,stride in enumerate((8,4,2,1),1):
        key = f"stage{i}"
        K = scale_intrinsics(batch.K,1/stride,1/stride)
        embedded = torch.zeros_like(T)
        embedded[:,:,:3,:3] = K
        projections[key] = torch.stack((T,embedded),dim=2)
        intrinsics[key] = K[:,0]
    axes = torch.lerp(minimum[:,None],maximum[:,None],torch.linspace(0,1,192,device=T.device)[None])
    outputs = model(rgb,projections,intrinsics,axes)
    return outputs["depth"],outputs["photometric_confidence"],{
        f"stage{i}":list(outputs[f"stage{i}"]["depth"].shape) for i in range(1,5)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=PINS,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--scene",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--checkpoint",type=Path)
    checkpoint.add_argument("--untrained-smoke",action="store_true")
    parser.add_argument("--sha256",help="Require this SHA-256 when loading an author checkpoint")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--sources",type=int,default=2)
    parser.add_argument("--seed",type=int,default=123)
    parser.add_argument("--interval-scale",type=float,default=1.,
                        help="Explicit scale of the camera depth interval; use the same value for common-bound comparisons")
    args = parser.parse_args()
    if args.sha256 and args.checkpoint is None:
        parser.error("--sha256 requires --checkpoint")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    _verify(args.repo,args.model)
    sys.path.insert(0,str(args.repo.resolve()))
    model = _model(args.model).to(args.device).eval()
    weight_sha = None
    if args.checkpoint is not None:
        weight_sha = digest(args.checkpoint)
        if args.sha256 and weight_sha != args.sha256.lower():
            raise ValueError("Author checkpoint SHA-256 mismatch")
        payload = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        weights = payload.get("model",payload)
        state = {k.removeprefix("module."):w for k,w in weights.items()}
        if len(state) != len(weights):
            raise ValueError("Duplicate author checkpoint keys after prefix normalization")
        model.load_state_dict(state,strict=True)
    data = dict(unit="mm",sources=args.sources,depth_count=192,interval_scale=args.interval_scale)
    scene = CalibratedScene(args.scene,**data)
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"inputs.json",scene.inputs)
    save_json(args.out/"config.json",dict(model=args.model,data=data,seed=args.seed))
    refs = []
    with torch.inference_mode():
        for i,ref in enumerate(scene.refs):
            batch = scene[i].to(args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            depth,confidence,shapes = _forward(args.model,model,batch)
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter()-start
            expected = (1,*scene.views[ref].rgb.shape[:2])
            if (depth.shape != expected or confidence.shape != expected or not torch.isfinite(depth).all()
                    or not torch.isfinite(confidence).all() or not (depth > 0).all()):
                raise ValueError(f"Unexpected author prediction for view {ref}")
            np.savez_compressed(args.out/f"{ref:08d}.npz",z_mm=depth[0].cpu().numpy(),confidence=confidence[0].cpu().numpy())
            refs.append(dict(ref=ref,sources=scene.pairs[ref],seconds=elapsed,stage_shapes=shapes))
    report = dict(
        model=args.model,author_revision=PINS[args.model],checkpoint_sha256=weight_sha,
        device=args.device,parameters=sum(p.numel() for p in model.parameters()),views=refs,
        inference_s=sum(row["seconds"] for row in refs),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
        mode="checkpoint_inference" if weight_sha else "untrained_forward",
    )
    save_json(args.out/"run.json",report)


if __name__ == "__main__":
    main()
