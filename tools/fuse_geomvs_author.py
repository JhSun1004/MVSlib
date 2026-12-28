"""Run the pinned GeoMVSNet DTU PCD alternative on archived predictions."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from mvslib.benchmark import digest, save_json
from mvslib.neural.author_former import check_author_repo
from mvslib.neural.datasets import CalibratedScene
from upstream_predict import PINS


def _pfm(path,field):
    with path.open("xb") as stream:
        stream.write(f"Pf\n{field.shape[1]} {field.shape[0]}\n-1.0\n".encode())
        np.flipud(field).astype("<f4").tofile(stream)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","scene","predictions","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--scan-id",type=int,required=True)
    parser.add_argument("--votes",type=int,default=4)
    parser.add_argument("--confidence",type=float,default=.5)
    args=parser.parse_args()
    if args.scan_id < 0:
        raise ValueError("Scan ID must be nonnegative")
    rev=PINS["geomvsnet"]
    repo=check_author_repo(args.repo,rev,("fusions/dtu/pcd.py",))
    cfg=json.loads((args.predictions/"config.json").read_text())
    report=json.loads((args.predictions/"run.json").read_text())
    if cfg["model"]!="geomvsnet" or report["author_revision"]!=rev:
        raise ValueError("Expected predictions from the pinned GeoMVSNet graph")
    scene=CalibratedScene(args.scene,**cfg["data"])
    if scene.inputs!=json.loads((args.predictions/"inputs.json").read_text()):
        raise ValueError("Prediction provenance differs from the RGB and camera inputs")
    if [(x["ref"],x["sources"]) for x in report["views"]]!=list(scene.pairs.items()):
        raise ValueError("Prediction must include the original ordered reference graph")
    if not 1<=args.votes<=min(map(len,scene.pairs.values())) or not 0<=args.confidence<=1:
        raise ValueError("Filter thresholds must fit the recorded source graph")
    args.out.mkdir(parents=True,exist_ok=False)
    args.out=args.out.resolve()
    staged=args.out/f"scan{args.scan_id}"
    for p in (staged/"images",staged/"depth_est",staged/"confidence",args.out/"Cameras"):
        p.mkdir(parents=True)
    (staged/"cams").symlink_to((args.scene/"cams").resolve(),target_is_directory=True)
    (args.out/"scene-list.txt").write_text(staged.name+"\n")
    rows=[str(len(scene.refs))]
    for ref,sources in scene.pairs.items():
        rows.extend((str(ref)," ".join([str(len(sources)),*(f"{s} 1" for s in sources)])))
        stem=f"{ref:08d}"
        image=next(p for p in (args.scene/"images").glob(stem+".*") if p.suffix in (".jpg",".jpeg",".png"))
        (staged/"images"/(stem+".jpg")).symlink_to(image.resolve())
        with np.load(args.predictions/(stem+".npz"),allow_pickle=False) as arrays:
            for field,folder in (("z_mm","depth_est"),("confidence","confidence")):
                value=arrays[field]
                if value.shape!=scene.views[ref].rgb.shape[:2] or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {field} grid for {ref}")
                _pfm(staged/folder/(stem+".pfm"),value)
    (args.out/"Cameras/pair.txt").write_text("\n".join(rows)+"\n")
    argv=[sys.executable,"-B",str(repo/"fusions/dtu/pcd.py"),"--testpath",str(args.out),
          "--testlist",str(args.out/"scene-list.txt"),"--outdir",str(args.out),"--logdir",str(args.out),
          "--nolog","--plydir",str(args.out/"ply"),"--num_worker","1",
          "--conf",str(args.confidence),"--thres_view",str(args.votes)]
    start=perf_counter()
    with (args.out/"author.log").open("x") as log:
        subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed=perf_counter()-start
    from plyfile import PlyData

    cloud=args.out/f"ply/mvsnet{args.scan_id:03d}.ply"
    count=PlyData.read(str(cloud))["vertex"].count
    if not count:
        raise ValueError("The author PCD filter produced an empty cloud")
    save_json(args.out/"run.json",dict(protocol="geomvsnet_author_dtu_pcd",points=count,
              fusion_s=elapsed,cloud_sha256=digest(cloud),votes=args.votes,
              confidence=args.confidence,author_revision=rev))


if __name__=="__main__":
    main()
