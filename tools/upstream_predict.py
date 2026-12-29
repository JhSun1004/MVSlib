"""Run pinned author models on calibrated scenes."""

import argparse
import json
import importlib
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from mvslib.geometry_inputs import deployment_normal_hashes
from mvslib.benchmark import digest, save_json
from mvslib.neural.author_former import check_author_repo
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.geometry import scale_intrinsics

PINS = {
    "patchmatchnet":"8dc6cb40bdb7053e856598b378425c76a9dcf5e0",
    "geomvsnet":"8ee8fd2cb06989f589e201cc9d15ad3189e4c563",
    "ucsnet":"a1361810f47b420941a1e7b32e24f37c305f0953",
    "gomvs":"3ff3c51603480247e39889496c6a2caaaa00fe95",
}


class _Torch12Functional:
    """Keep the pinned UCS-Net warp's historical grid_sample convention."""

    def __getattr__(self,name):
        return getattr(torch.nn.functional,name)

    @staticmethod
    def grid_sample(*args,**kwargs):
        kwargs.setdefault("align_corners",True)
        return torch.nn.functional.grid_sample(*args,**kwargs)


def _model(name):
    if name == "patchmatchnet":
        cls = importlib.import_module("models.net").PatchmatchNet
        return cls([.005,.0125,.025],[6,4,2],[1,2,2],[8,8,16],[0,8,16],[9,9,9])
    if name == "ucsnet":
        graph=importlib.import_module("networks.ucsnet")
        importlib.import_module("networks.submodules").F=_Torch12Functional()
        return graph.UCSNet()
    if name == "gomvs":
        return importlib.import_module("models.GoMVSNet").GoMVS(mode="test")
    cls = importlib.import_module("models.geomvsnet").GeoMVSNet
    return cls(4,[8,8,4,4],[.5,.5,.5,1],8,8,[8,8,4,4])


def _forward(name,model,batch,normal=None):
    rgb = list(batch.rgb.unbind(1))
    T = batch.world_to_camera.clone()
    T[:,:,:3,3] *= 1000.
    minimum, maximum = (batch.bounds * 1000).unbind(1)
    if name == "patchmatchnet":
        depth,conf,stages = model(rgb,batch.K.clone(),T,minimum,maximum)
        return depth[:,0],conf,{str(i):[list(d.shape) for d in values] for i,values in stages.items()}

    three_stage = name in {"ucsnet","gomvs"}
    grid = 32 if three_stage else 64
    if any(size % grid for size in batch.rgb.shape[-2:]):
        raise ValueError(f"Use RGB dimensions divisible by {grid} for {name}")
    projections,intrinsics = {},{}
    for i,stride in enumerate((4,2,1) if three_stage else (8,4,2,1),1):
        key = f"stage{i}"
        K = scale_intrinsics(batch.K,1/stride,1/stride)
        embedded = torch.zeros_like(T)
        embedded[:,:,:3,:3] = K
        projections[key] = torch.stack((T,embedded),dim=2)
        intrinsics[key] = K[:,0]
    axes = torch.lerp(minimum[:,None],maximum[:,None],torch.linspace(0,1,192,device=T.device)[None])
    if name=="ucsnet":
        outputs=model(batch.rgb,projections,axes)
        final=outputs["stage3"]
        return final["depth"],final["confidence"],{k:list(v["depth"].shape) for k,v in outputs.items()}
    if name == "gomvs":
        outputs = model(batch.rgb,projections,axes,normal_mono=normal)
        return outputs["depth"],outputs["photometric_confidence"],{
            f"stage{i}":list(outputs[f"stage{i}"]["depth"].shape) for i in range(1,4)
        }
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
    parser.add_argument("--only-refs",nargs="+",type=int)
    parser.add_argument("--normals",type=Path,help="GoMVS reference normals, zero-padded physical ID.npy, RGB aligned CHW in [0,1]")
    parser.add_argument("--normal-manifest",type=Path,help="GoMVS deployment-normal provenance JSON")
    parser.add_argument("--preflight",action="store_true",help="Validate scene and asset identities without loading the model")
    parser.add_argument("--check-runtime",action="store_true",help="Import the pinned GoMVS graph during preflight")
    parser.add_argument("--deterministic",action="store_true")
    parser.add_argument("--cudnn-tf32",choices=("runtime-default","off","on"),default="runtime-default")
    args = parser.parse_args()
    if (args.model == "gomvs") != (args.normals is not None):
        parser.error("GoMVS requires --normals. This input is specific to GoMVS.")
    if args.check_runtime and not (args.model == "gomvs" and args.preflight):
        parser.error("--check-runtime requires GoMVS --preflight")
    if args.normal_manifest and args.model != "gomvs":
        parser.error("--normal-manifest is specific to GoMVS")
    if args.model == "gomvs" and args.checkpoint and not (args.sha256 and args.normal_manifest):
        parser.error("Real GoMVS checkpoints require --sha256 and --normal-manifest")
    if args.sha256 and args.checkpoint is None:
        parser.error("--sha256 requires --checkpoint")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.deterministic:
        if args.device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8",":16:8"):
            parser.error("Deterministic CUDA needs CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        torch.use_deterministic_algorithms(True)
    if args.cudnn_tf32 != "runtime-default":
        if args.device != "cuda":
            parser.error("--cudnn-tf32 applies only to CUDA inference")
        torch.backends.cudnn.allow_tf32 = args.cudnn_tf32 == "on"
    repo=check_author_repo(args.repo,PINS[args.model],("networks",) if args.model=="ucsnet" else ("models",))
    weight_sha = digest(args.checkpoint) if args.checkpoint else None
    if args.sha256 and weight_sha != args.sha256.lower():
        raise ValueError("Author checkpoint SHA-256 mismatch")
    data = dict(unit="mm",sources=args.sources,depth_count=192,interval_scale=args.interval_scale)
    scene = CalibratedScene(args.scene,**data)
    selected=set(scene.refs) if args.only_refs is None else set(args.only_refs)
    if selected-set(scene.refs):
        raise ValueError("Unknown reference IDs")
    normal_hashes = {}
    if args.normal_manifest:
        normal_hashes = deployment_normal_hashes(args.scene,args.normals,args.normal_manifest,sorted(selected))
    elif args.normals:
        normal_hashes = {str(ref):digest(args.normals/f"{ref:08d}.npy") for ref in sorted(selected)}
    if args.preflight:
        if args.model == "gomvs":
            for ref in selected:
                shape = scene.views[ref].rgb.shape[:2]
                if (any(x % 32 for x in shape) or len(scene.pairs[ref]) != args.sources or
                        any(scene.views[src].rgb.shape[:2] != shape for src in scene.pairs[ref])):
                    raise ValueError(f"GoMVS requires paired RGB grids divisible by 32 and a full source list at {ref}")
        if args.check_runtime:
            sys.path.insert(0,str(repo))
            importlib.import_module("models.GoMVSNet")
        print(json.dumps(dict(mode="preflight",model=args.model,revision=PINS[args.model],
                              checkpoint_sha256=weight_sha, references=sorted(selected),
                              torch_version=torch.__version__, torch_cuda_build=torch.version.cuda,
                              author_graph_imported=args.check_runtime,
                              encoded_normal_sha256=normal_hashes,inputs=scene.inputs),indent=2))
        return
    sys.path.insert(0,str(repo))
    model = _model(args.model).to(args.device).eval()
    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        weights = payload.get("model",payload)
        state = {k.removeprefix("module."):w for k,w in weights.items()}
        if len(state) != len(weights):
            raise ValueError("Duplicate author checkpoint keys after prefix normalization")
        model.load_state_dict(state,strict=True)
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"inputs.json",scene.inputs)
    save_json(args.out/"config.json",dict(model=args.model,data=data,seed=args.seed))
    refs = []
    with torch.inference_mode():
        for i,ref in enumerate(scene.refs):
            if ref not in selected:
                continue
            batch = scene[i].to(args.device)
            normal = None
            if args.normals is not None:
                array = np.load(args.normals/f"{ref:08d}.npy",allow_pickle=False)
                if (array.shape != (3,*batch.rgb.shape[-2:]) or
                        not np.isfinite(array).all() or (array<0).any() or (array>1).any()):
                    raise ValueError(f"GoMVS needs RGB-grid finite CHW normals in [0,1] for {ref}")
                normal = torch.as_tensor(array,dtype=torch.float32,device=args.device)[None]*2-1
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            depth,confidence,shapes = _forward(args.model,model,batch,normal)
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
        precision=dict(cudnn_tf32=torch.backends.cudnn.allow_tf32,
                       matmul_tf32=torch.backends.cuda.matmul.allow_tf32),
        deterministic=args.deterministic,full_scene=len(refs)==len(scene),
        warp_align_corners=True if args.model=="ucsnet" else None,
        mode="checkpoint_inference" if weight_sha else "untrained_forward",
    )
    if args.normals is not None:
        report["encoded_normal_sha256"] = normal_hashes
    if args.normal_manifest:
        report["normal_manifest_sha256"] = digest(args.normal_manifest)
    save_json(args.out/"run.json",report)


if __name__ == "__main__":
    main()
