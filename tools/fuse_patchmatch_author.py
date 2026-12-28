"""Run the pinned PatchmatchNet author filter on archived calibrated predictions."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from mvslib.benchmark import digest, save_json
from mvslib.neural.author_former import check_author_repo
from mvslib.neural.datasets import CalibratedScene
from upstream_predict import PINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "scene", "predictions", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--votes",type=int,default=5)
    parser.add_argument("--photo",type=float,default=.5)
    parser.add_argument("--relative-depth",type=float,default=.01)
    parser.add_argument("--pixels",type=float,default=1.)
    args = parser.parse_args()
    repo=check_author_repo(args.repo,PINS["patchmatchnet"],("eval.py","models","datasets","utils.py"))
    cfg=json.loads((args.predictions/"config.json").read_text())
    report=json.loads((args.predictions/"run.json").read_text())
    if cfg["model"]!="patchmatchnet" or report["author_revision"]!=PINS["patchmatchnet"]:
        raise ValueError("Expected predictions from the pinned PatchmatchNet graph")
    scene=CalibratedScene(args.scene,**cfg["data"])
    if scene.inputs != json.loads((args.predictions/"inputs.json").read_text()):
        raise ValueError("Prediction provenance differs from the calibration input")
    actual=[(row["ref"],row["sources"]) for row in report["views"]]
    if actual!=list(scene.pairs.items()):
        raise ValueError("Physical view order or source order changed")
    if (not 1<=args.votes<=min(map(len,scene.pairs.values()))
            or not 0<=args.photo<=1 or not all(np.isfinite(x) and x>0 for x in (args.relative_depth,args.pixels))):
        raise ValueError("Invalid filter thresholds for this source graph")
    sys.path.insert(0,str(repo))
    authors=import_module("eval")
    io=import_module("datasets.data_io")
    ply=import_module("plyfile")
    args.out.mkdir(parents=True,exist_ok=False)
    staged=args.out/"author-input"
    images=staged/"images"
    images.mkdir(parents=True)
    (staged/"cams").symlink_to((args.scene/"cams").resolve(),target_is_directory=True)
    pair_lines=[str(len(scene.refs))]
    for ref,source_ids in scene.pairs.items():
        sources=" ".join(f"{source} 1.0" for source in source_ids)
        pair_lines.extend((str(ref),f"{len(source_ids)} {sources}"))
    (staged/"pair.txt").write_text("\n".join(pair_lines)+"\n")
    for ref in scene.refs:
        stem=f"{ref:08d}"
        image=next(file for file in (args.scene/"images").glob(stem+".*")
                   if file.suffix in (".jpeg",".jpg",".png"))
        (images/(stem+".jpg")).symlink_to(image.resolve())
        with np.load(args.predictions/(stem+".npz"),allow_pickle=False) as arrays:
            for key,path in (("z_mm","depth_est"),("confidence","confidence")):
                field=arrays[key]
                if field.shape!=scene.views[ref].rgb.shape[:2] or not np.isfinite(field).all():
                    raise ValueError(f"Invalid {key} grid for reference {ref}")
                (args.out/path).mkdir(exist_ok=True)
                io.save_map(str(args.out/path/(stem+".pfm")),field.astype(np.float32)[...,None])
    settings=SimpleNamespace(input_folder=str(staged),output_folder=str(args.out),image_max_dim=-1,
                             file_format=".pfm",photo_thres=args.photo,geo_mask_thres=args.votes,
                             geo_depth_thres=args.relative_depth,geo_pixel_thres=args.pixels,display=False)
    start=perf_counter()
    authors.filter_depth(settings)
    elapsed=perf_counter()-start
    cloud=args.out/"fused.ply"
    points=ply.PlyData.read(str(cloud))["vertex"].count
    if not points:
        raise ValueError("The author filter produced an empty cloud")
    save_json(args.out/"run.json",dict(protocol="patchmatchnet_author_filter",points=points,
              fusion_s=elapsed,cloud_sha256=digest(cloud),photo_threshold=args.photo,
              relative_depth=args.relative_depth,pixel_threshold=args.pixels,votes=args.votes,
              sources=cfg["data"]["sources"],author_revision=PINS["patchmatchnet"]))


if __name__=="__main__":
    main()
