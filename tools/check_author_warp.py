"""Compare MVSlib to the explicit grid convention of one pinned author function."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import torch
from torch.nn.functional import grid_sample
from mvslib.neural.geometry import warp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("author_repo",type=Path,help="Local alibaba/cascade-stereo clone")
args = parser.parse_args()
revision = "2ae7da65515c82025383a0fbee8d6fe063dc7101"
file = "CasMVSNet/models/module.py"
source = subprocess.check_output(
    ["git","-C",str(args.author_repo),"show",f"{revision}:{file}"],text=True,
)
tree = ast.parse(source)
function = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="homo_warping")
code = compile(ast.Module(body=[function],type_ignores=[]),str(file),"exec")

torch.set_num_threads(2)
g = torch.Generator().manual_seed(234)
src = torch.rand(1,3,11,15,generator=g)
K0 = torch.tensor([[[8.,0,6.],[0,9.,4.],[0,0,1.]]])
K1 = torch.tensor([[[8.4,0,6.2],[0,8.8,4.1],[0,0,1.]]])
ref = torch.eye(4)[None]
src_pose = ref.clone()
src_pose[:,0,3] = .045
src_pose[:,1,3] = -.01
z = torch.linspace(.3,.8,6)[:,None,None] + torch.linspace(-.013,.013,15)[None,None,:]
z = z.expand(6,11,15).contiguous()[None]
p0 = ref.clone()
p1 = src_pose.clone()
p0[:,:3] = K0@ref[:,:3]
p1[:,:3] = K1@src_pose[:,:3]
ours, valid = warp(src,z,K0,K1,ref,src_pose)
valid = valid[:,None].expand_as(ours)
report = {"valid_samples":int(valid.sum())}
for align in (True,False):
    env = {"torch":torch,"F":SimpleNamespace(grid_sample=lambda *a,**kw: grid_sample(*a,align_corners=align,**kw))}
    exec(code,env)
    other = env["homo_warping"](src,p1,p0,z)
    delta = (other[valid]-ours[valid]).abs()
    report[f"author_align_corners_{align}"] = {"max_error":delta.max().item(),"mean_error":delta.mean().item()}
assert report["author_align_corners_True"]["max_error"] < 1e-5
print(json.dumps(report,indent=2))
