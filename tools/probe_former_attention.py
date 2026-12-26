"""Verify the operators used by a pinned MVSFormer++ attention backend."""

import argparse
from collections import Counter
from functools import wraps
from importlib import import_module
from pathlib import Path

import torch

from mvslib.benchmark import digest, save_json
from mvslib.neural.author_former import former_forward, load_former
from mvslib.neural.datasets import CalibratedScene


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("repo","checkpoint","scene","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--backend",choices=("flash-attn","torch-sdpa"),required=True)
    parser.add_argument("--ref",type=int,required=True)
    args=parser.parse_args()
    if digest(args.checkpoint)!=args.sha256.lower():
        raise ValueError("Checkpoint SHA-256 mismatch")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    scene=CalibratedScene(args.scene,sources=4,depth_count=192,interval_scale=1.06)
    batch=scene[scene.refs.index(args.ref)].to("cuda")
    model,info=load_former(args.repo,args.checkpoint,attention_backend=args.backend)
    model=model.to("cuda").eval()
    attention=import_module("models.dino.layers.attention")
    calls=Counter()
    origins={}

    def count(function,key):
        @wraps(function)
        def run(q,*args,**kwargs):
            calls[f"{key}:{q.dtype}"]+=1
            return function(q,*args,**kwargs)
        return run

    for key in ("flash_attn_func","flash_attn_qkvpacked_func"):
        function=getattr(attention,key)
        origins[key]=function.__module__
        setattr(attention,key,count(function,key))
    with torch.inference_mode():
        first=former_forward(model,batch,amp=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            second=former_forward(model,batch,amp=True)
            torch.cuda.synchronize()
    operators={event.key:event.count for event in profile.key_averages()
               if "scaled_dot_product" in event.key or "flash_attn" in event.key}
    if not calls:
        raise RuntimeError("The pinned network did not call the expected attention interface")
    differences={name:float((a-b).abs().max()) for name,a,b in zip(("depth_mm","confidence"),first,second)}
    save_json(args.out,dict(ref=args.ref,backend=info["attention_backend"],call_counts=dict(calls),
                           function_origins=origins,operators=operators,repeat_max=differences))


if __name__=="__main__":
    main()
