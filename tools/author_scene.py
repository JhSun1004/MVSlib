"""Run a full calibrated scene using author weights and record native stage tensors."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mvslib.benchmark import digest,save_json
from mvslib.neural.author_cascade import AuthorCascade,cascade_state_dict,CAS_REVISION
from mvslib.neural.author_former import FORMER_REVISION,former_forward,load_former,_shared_author_inputs
from mvslib.neural.datasets import CalibratedScene
from mvslib.neural.legacy_cascade import LEGACY_SHA256,load_legacy_cascade
from check_author_cascade import author_model


def _tensor_summary(value):
    a = value.detach().float().cpu().contiguous().numpy()
    if not np.isfinite(a).all():
        raise FloatingPointError("Author stage tensor contains nonfinite values")
    return dict(shape=list(value.shape),dtype=str(value.dtype),minimum=float(a.min()),
                maximum=float(a.max()),sha256_fp32=hashlib.sha256(a.tobytes()).hexdigest())


def _stage_summary(stage,stride,candidates,logits,probability,depth,confidence,projection):
    fields = dict(candidates_mm=candidates,logits=logits,probability=probability,
                  depth_mm=depth,confidence=confidence,projection=projection)
    result = dict(stage=stage,stride=stride,fields={k:_tensor_summary(v) for k,v in fields.items()})
    diff = candidates[:,1:]-candidates[:,:-1]
    result["candidate_order"] = "ascending_z" if (diff > 0).all() else (
        "descending_z" if (diff < 0).all() else "non_strict_or_mixed"
    )
    result["probability_sum_max_error"]=float((probability.float().sum(1)-1).abs().max())
    return result


def _cascade_oracle(oracle,rgb,projections,axis):
    logits,candidates = [],[]
    regs = [
        layer.register_forward_hook(lambda _layer,_inputs,out:logits.append(out[:,0]))
        for layer in oracle.cost_regularization
    ]
    def capture_axis(_layer,inputs,kwargs):
        candidates.append(kwargs["depth_values"] if "depth_values" in kwargs else inputs[2])

    reg = oracle.DepthNet.register_forward_pre_hook(capture_axis,with_kwargs=True)
    try:
        result = oracle(rgb,projections,axis)
    finally:
        reg.remove()
        for handle in regs:
            handle.remove()
    return result,candidates,logits


def _difference(native,other):
    error=(native.float()-other.float()).abs()
    return dict(maximum=float(error.max()),mean=float(error.mean()))


@contextmanager
def _capture_former_stages(model, records):
    """Capture the tensors passed to the pinned StageNet and its cost regularizer."""
    with ExitStack() as cleanup:
        for stage, fusion in enumerate(model.fusions, 1):
            original = fusion.forward

            def capture(forward, index):
                @wraps(forward)
                def wrapped(features, *args, **kwargs):
                    records[f"stage{index}_features"] = features
                    return forward(features, *args, **kwargs)
                return wrapped

            def capture_cost(index):
                def record(_layer, inputs):
                    records[f"stage{index}_cost"] = inputs[0]
                return record

            fusion.forward = capture(original, stage)
            cleanup.callback(setattr, fusion, "forward", original)
            handle = fusion.cost_reg.register_forward_pre_hook(capture_cost(stage))
            cleanup.callback(handle.remove)
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("casmvsnet","mvsformerpp"),required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--scene",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sources",type=int,default=4)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--trace-refs",nargs="*",type=int,default=[])
    p.add_argument("--only-refs",nargs="+",type=int)
    p.add_argument("--trace-arrays",action="store_true",help="Save author stage feature, cost and output arrays for trace refs")
    p.add_argument("--former-tf32",choices=("off","on","runtime-default"),default="runtime-default")
    p.add_argument("--oracle",action="store_true")
    p.add_argument("--bf16",action="store_true")
    p.add_argument("--deterministic",action="store_true",help="Require deterministic PyTorch algorithms")
    p.add_argument("--attention-backend",choices=("torch-sdpa","flash-attn"),default="torch-sdpa")
    p.add_argument("--sdpa-kernel",choices=("auto","flash","math"),default="auto")
    p.add_argument("--cas-kernels",choices=("fp32","aten","runtime-default"),default="fp32",
                   help="CasMVSNet CUDA FP32 math, ATen convolution control, or unmodified runtime defaults")
    args=p.parse_args()
    if (args.oracle and args.model!="casmvsnet") or (args.bf16 and (args.model!="mvsformerpp" or args.device!="cuda")):
        p.error("CasMVSNet oracle is FP32; --bf16 applies to CUDA MVSFormer++")
    if args.sdpa_kernel != "auto" and (args.model != "mvsformerpp" or args.attention_backend != "torch-sdpa"):
        p.error("--sdpa-kernel requires MVSFormer++ with the torch-sdpa adapter")
    if args.trace_arrays and (args.model!="mvsformerpp" or not args.trace_refs):
        p.error("--trace-arrays requires MVSFormer++ and explicit --trace-refs")
    if args.deterministic:
        if args.device=="cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8",":16:8"):
            p.error("--deterministic on CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    device=torch.device(args.device)
    if args.model=="casmvsnet" and device.type=="cuda" and args.cas_kernels!="runtime-default":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.enabled=args.cas_kernels!="aten"
    if args.model=="mvsformerpp" and device.type=="cuda" and args.former_tf32!="runtime-default":
        torch.backends.cuda.matmul.allow_tf32=args.former_tf32=="on"
        torch.backends.cudnn.allow_tf32=args.former_tf32=="on"
    sha=digest(args.checkpoint)
    if sha!=args.sha256.lower():
        raise ValueError("Checkpoint SHA-256 differs from the nominated artifact")
    cfg=dict(model=args.model,data=dict(unit="mm",sources=args.sources,depth_count=192,interval_scale=1.06))
    scene=CalibratedScene(args.scene,**cfg["data"])
    if min(map(len,scene.pairs.values()))<args.sources or set(args.trace_refs)-set(scene.refs):
        raise ValueError("Scene is missing sources or requested trace references")
    allowed_refs = set(scene.refs) if args.only_refs is None else set(args.only_refs)
    if allowed_refs-set(scene.refs) or set(args.trace_refs)-allowed_refs:
        raise ValueError("Selected references must exist and include all trace references")
    oracle=None
    if args.model=="casmvsnet":
        payload=load_legacy_cascade(args.checkpoint.read_bytes()) if sha==LEGACY_SHA256 else torch.load(
            args.checkpoint,map_location="cpu",weights_only=True,
        )
        model=AuthorCascade().to(device).eval()
        model.load_state_dict(cascade_state_dict(payload,model),strict=True)
        if args.oracle:
            oracle=author_model(args.repo).to(device).eval()
            oracle.load_state_dict({k.removeprefix("module."):v for k,v in payload.get("model",payload).items()},strict=True)
        info=dict(architecture="CasMVSNet FPN",stage_depth_counts=[48,32,8],warp_align_corners=True)
        revision=CAS_REVISION
    else:
        model,info=load_former(args.repo,args.checkpoint,attention_backend=args.attention_backend,sdpa_kernel=args.sdpa_kernel)
        model=model.to(device).eval()
        revision=FORMER_REVISION
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"config.json",cfg)
    save_json(args.out/"inputs.json",scene.inputs)
    oracle_dir=args.out/"oracle"
    if oracle:
        oracle_dir.mkdir()
        save_json(oracle_dir/"config.json",cfg)
        save_json(oracle_dir/"inputs.json",scene.inputs)
    report=dict(
        protocol="author_checkpoint_calibrated_scene",model=args.model,revision=revision,
        checkpoint_sha256=sha,
        selected_views=len(allowed_refs), full_scene=len(allowed_refs)==len(scene.refs),
        sdpa_enabled=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                          math=torch.backends.cuda.math_sdp_enabled(),
                          mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled()),
        torch_version=str(torch.__version__),device=str(device),bf16=args.bf16,
        parameters=sum(x.numel() for x in model.parameters()),model_spec=info,views=[],
        precision=dict(
            cudnn_enabled=torch.backends.cudnn.enabled,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cas_kernels=args.cas_kernels if args.model=="casmvsnet" else None,
        ),
    )
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync=lambda:torch.cuda.synchronize(device) if device.type=="cuda" else None
    with torch.inference_mode():
        for i,ref in enumerate(scene.refs):
            if ref not in allowed_refs:
                continue
            batch=scene[i].to(device)
            arrays = {}
            keep_arrays = args.trace_arrays and ref in args.trace_refs
            sync()
            start=perf_counter()
            if args.model=="casmvsnet":
                pred=model(batch)
                depth,conf=pred.depth*1000,pred.confidence
            else:
                if keep_arrays:
                    with _capture_former_stages(model,arrays):
                        depth,conf,stages=former_forward(model,batch,amp=args.bf16)
                else:
                    depth,conf,stages=former_forward(model,batch,amp=args.bf16)
            sync()
            seconds=perf_counter()-start
            if depth.shape!=conf.shape or depth.shape[-2:]!=scene.views[ref].rgb.shape[:2]:
                raise ValueError("Prediction cannot be aligned to the prepared RGB grid")
            if not (depth.isfinite().all() and conf.isfinite().all() and (depth>0).all()):
                raise FloatingPointError("Invalid author depth/confidence")
            row=dict(ref=ref,sources=scene.pairs[ref],seconds=seconds,rgb_shape=list(batch.rgb.shape))
            if oracle:
                rgb,calibrated,axis=_shared_author_inputs(batch,192,(4,2,1),False)
                sync()
                started=perf_counter()
                expected,candidates,logits=_cascade_oracle(oracle,rgb,calibrated,axis)
                sync()
                row["oracle_seconds"]=perf_counter()-started
                row["oracle_differences"]=[]
                for j,s in enumerate(pred.stages,1):
                    other=expected[f"stage{j}"]
                    row["oracle_differences"].append(dict(
                        stage=j,candidates_mm=_difference(s.candidates*1000,candidates[j-1]),
                        logits=_difference(s.logits,logits[j-1]),
                        probability=_difference(s.probability,logits[j-1].softmax(1)),
                        depth_mm=_difference(s.depth*1000,other["depth"]),
                        confidence=_difference(s.confidence,other["photometric_confidence"]),
                    ))
                np.savez_compressed(oracle_dir/f"{ref:08d}.npz",z_mm=expected["depth"][0].cpu().numpy(),
                                    confidence=expected["photometric_confidence"][0].cpu().numpy())
            if ref in args.trace_refs:
                if args.model=="casmvsnet":
                    rgb,projections,_=_shared_author_inputs(batch,192,(4,2,1),False)
                    rows=[_stage_summary(j,s.stride,s.candidates*1000,s.logits,s.probability,
                           s.depth*1000,s.confidence,projections[f"stage{j}"])
                          for j,s in enumerate(pred.stages,1)]
                else:
                    rgb,projections,_=_shared_author_inputs(batch,192,(8,4,2,1),True)
                    rows=[_stage_summary(j,s.stride,s.candidates_mm,s.logits,s.probability,
                           s.depth_mm,s.confidence,projections[f"stage{j}"])
                          for j,s in enumerate(stages,1)]
                if keep_arrays:
                    for j,stage in enumerate(stages,1):
                        for field in ("candidates_mm","logits","probability","depth_mm","confidence"):
                            arrays[f"stage{j}_{field}"] = getattr(stage,field)
                    np.savez(args.out/f"stage-arrays-{ref:08d}.npz",
                             **{k:v.detach().float().cpu().numpy() for k,v in arrays.items()})
                save_json(args.out/f"trace-{ref:08d}.json",dict(ref=ref,stages=rows,rgb=_tensor_summary(rgb)))
            np.savez_compressed(args.out/f"{ref:08d}.npz",
                                z_mm=depth[0].cpu().numpy(),confidence=conf[0].cpu().numpy())
            report["views"].append(row)
            # Keep partial progress readable without presenting the run as completed.
            save_json(args.out/"progress.json",dict(completed=len(report["views"]),total=len(allowed_refs)))
    report["inference_s"]=sum(v["seconds"] for v in report["views"])
    report["oracle_inference_s"]=sum(v.get("oracle_seconds",0) for v in report["views"]) if oracle else None
    report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
    report["allocation_scope"] = "native_and_oracle" if oracle else "single_model"
    save_json(args.out/"run.json",report)
    if oracle:
        save_json(oracle_dir/"run.json",dict(
            protocol="pinned_casmvsnet_oracle",model="casmvsnet",revision=revision,
            checkpoint_sha256=sha,device=str(device),parameters=sum(p.numel() for p in oracle.parameters()),
            inference_s=report["oracle_inference_s"],allocation_scope=report["allocation_scope"],
            peak_cuda_allocated_bytes=report["peak_cuda_allocated_bytes"],
            views=[dict(ref=v["ref"],sources=v["sources"],seconds=v["oracle_seconds"]) for v in report["views"]],
        ))


if __name__=="__main__":
    main()
