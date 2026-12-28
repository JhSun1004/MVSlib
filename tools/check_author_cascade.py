"""Compare every stage to pinned author source and a locally supplied release checkpoint."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch
from torch.nn import functional as F

from mvslib.benchmark import digest
from mvslib.neural import MVSBatch
from mvslib.neural.author_cascade import AuthorCascade, CAS_REVISION, cascade_state_dict
from mvslib.neural.geometry import scale_intrinsics
from mvslib.neural.legacy_cascade import LEGACY_SHA256, load_legacy_cascade


class ExplicitGridSample:
    """Pin the pre-1.3 PyTorch default used by the author's normalized grid."""

    def __getattr__(self,name):
        return getattr(F,name)

    def grid_sample(self,*args,**kwargs):
        return F.grid_sample(*args,**kwargs,align_corners=True)


def author_model(repo):
    package = ModuleType("pinned_casmvsnet")
    package.__path__ = []
    sys.modules[package.__name__] = package
    # The pinned dense path imports an optional point-cloud helper it never calls.
    util = ModuleType("utils")
    util.local_pcd = None
    sys.modules["utils"] = util
    for name in ("module","cas_mvsnet"):
        path = f"CasMVSNet/models/{name}.py"
        source = subprocess.check_output(
            ["git","-C",str(repo),"show",f"{CAS_REVISION}:{path}"],text=True,
        )
        module = ModuleType(f"{package.__name__}.{name}")
        module.__package__ = package.__name__
        sys.modules[module.__name__] = module
        exec(compile(source,path,"exec"),module.__dict__)
        if name == "module":
            module.F = ExplicitGridSample()
    return sys.modules[f"{package.__name__}.cas_mvsnet"].CascadeMVSNet().eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("author_repo",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    sha = digest(args.checkpoint)
    if sha == LEGACY_SHA256:
        payload = load_legacy_cascade(args.checkpoint.read_bytes())
    else:
        payload = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    raw = payload.get("model",payload)
    oracle = author_model(args.author_repo)
    oracle.load_state_dict({k.removeprefix("module."):val for k,val in raw.items()},strict=True)
    native = AuthorCascade().eval()
    native.load_state_dict(cascade_state_dict(payload,native),strict=True)
    rgb = torch.rand((1,3,3,64,64),generator=torch.Generator().manual_seed(211))
    K = torch.tensor([[[72.,0,29.2],[0,74.,30.5],[0,0,1.]]])[None].expand(1,3,3,3).clone()
    T = torch.eye(4)[None,None].repeat(1,3,1,1)
    T[0,1,0,3] = .023
    T[0,2,1,3] = -.02
    bounds = torch.tensor([[.43,.90]])
    batch = MVSBatch(
        rgb,K,T,bounds,torch.tensor([[5,10,42]]),torch.ones((1,3),dtype=torch.bool),
    )
    T_mm = T.clone()
    T_mm[:,:,:3,3] *= 1000
    projections = {}
    for i,stride in enumerate((4,2,1)):
        intrinsics = torch.eye(4)[None,None].repeat(1,3,1,1)
        intrinsics[:,:,:3,:3] = scale_intrinsics(K,1/stride,1/stride)
        projections[f"stage{i+1}"] = torch.stack((T_mm,intrinsics),dim=2)
    rng = torch.lerp(bounds[:,:1]*1000,bounds[:,1:]*1000,torch.linspace(0,1,192)[None])
    oracle_logits = []
    for layer in oracle.cost_regularization:
        layer.register_forward_hook(lambda _layer,_inputs,output: oracle_logits.append(output[:,0]))
    rows = []
    with torch.inference_mode():
        expected = oracle(rgb,projections,rng)
        actual = native(batch)
    for i,stage in enumerate(actual.stages):
        ref = expected[f"stage{i+1}"]
        difference = {
            "stage":i+1,"logits_max_abs":(stage.logits-oracle_logits[i]).abs().max().item(),
            "depth_mm_max_abs":(stage.depth*1000-ref["depth"]).abs().max().item(),
            "confidence_max_abs":(stage.confidence-ref["photometric_confidence"]).abs().max().item(),
        }
        rows.append(difference)
        torch.testing.assert_close(stage.logits,oracle_logits[i],rtol=2e-4,atol=1e-4)
        torch.testing.assert_close(stage.depth*1000,ref["depth"],atol=.02,rtol=0)
        torch.testing.assert_close(stage.confidence,ref["photometric_confidence"],atol=.002,rtol=0)
    report = dict(author_revision=CAS_REVISION,author_sha256=sha,warp_align_corners=True,stages=rows)
    if args.out is not None:
        with args.out.open("x") as f:
            json.dump(report,f,indent=2)
            f.write("\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
