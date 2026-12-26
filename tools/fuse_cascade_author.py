"""Run the pinned CasMVSNet normal consistency rule on complete calibrated exports."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import numpy as np

from mvslib.benchmark import digest,save_json,write_ply
from mvslib.neural.author_cascade import CAS_REVISION
from mvslib.neural.datasets import CalibratedScene,fusion_views_mm
from mvslib.scene import backproject


def _author_filter(repo):
    path="CasMVSNet/test.py"
    text=subprocess.check_output(["git","-C",str(repo),"show",f"{CAS_REVISION}:{path}"],text=True)
    syntax=ast.parse(text)
    names={"reproject_with_depth","check_geometric_consistency"}
    functions=[node for node in syntax.body if isinstance(node,ast.FunctionDef) and node.name in names]
    if {node.name for node in functions}!=names:
        raise ValueError("Pinned author projection/filter functions missing")
    namespace=dict(np=np,cv2=cv2)
    exec(compile(ast.Module(body=functions,type_ignores=[]),path,"exec"),namespace)
    return namespace["check_geometric_consistency"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--scene",type=Path,required=True)
    p.add_argument("--prediction",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--confidence",type=float,default=.9)
    p.add_argument("--votes",type=int,default=2)
    args=p.parse_args()
    if not 0<=args.confidence<=1 or args.votes<1:
        p.error("Use finite confidence in [0,1] and positive source votes")
    cv2.setNumThreads(2)
    cfg=json.loads((args.prediction/"config.json").read_text())
    scene=CalibratedScene(args.scene,**cfg["data"])
    if not 1<=args.votes<=min(map(len,scene.pairs.values())):
        raise ValueError("Insufficient calibrated source views")
    inputs=json.loads((args.prediction/"inputs.json").read_text())
    if scene.inputs!=inputs:
        raise ValueError("Prediction and fusion calibration digests differ")
    views=fusion_views_mm(scene)
    depths={}
    for ref,view in views.items():
        with np.load(args.prediction/f"{ref:08d}.npz",allow_pickle=False) as maps:
            d,c=maps["z_mm"],maps["confidence"]
        if d.shape!=view.rgb.shape[:2] or c.shape!=d.shape or not (np.isfinite(d).all() and np.isfinite(c).all()):
            raise ValueError(f"Unaligned author depth grid for view {ref}")
        if (d<=0).any():
            raise ValueError("Pinned author normal fusion expects positive depth")
        depths[ref]=d,c
    check=_author_filter(args.repo)
    points,colors,statistics=[],[],[]
    start=perf_counter()
    for ref,sources in scene.pairs.items():
        view=views[ref]
        depth,confidence=depths[ref]
        photo=confidence>args.confidence
        counts=np.zeros(depth.shape,dtype=np.int32)
        summed=depth.copy()
        for j in sources:
            src=views[j]
            valid,back,_,_=check(depth,view.K,view.T,depths[j][0],src.K,src.T)
            counts+=valid
            summed+=back
        geometric=counts>=args.votes
        keep=geometric & photo
        averaged=summed/(counts+1)
        points.append(backproject(view,averaged)[keep])
        colors.append(view.rgb[keep])
        statistics.append(dict(ref=ref,accepted=int(keep.sum()),photo_fraction=float(photo.mean()),
                               geometric_fraction=float(geometric.mean())))
    elapsed=perf_counter()-start
    args.out.mkdir(parents=True,exist_ok=False)
    cloud=args.out/"cloud.ply"
    xyz=np.concatenate(points)
    write_ply(cloud,xyz,np.concatenate(colors))
    save_json(args.out/"run.json",dict(
        protocol="casmvsnet_author_normal",revision=CAS_REVISION,points=len(xyz),
        cloud_sha256=digest(cloud),fusion_s=elapsed,confidence_threshold=args.confidence,
        source_votes=args.votes,views=statistics,
    ))


if __name__=="__main__":
    main()
