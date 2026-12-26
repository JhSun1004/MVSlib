"""Score named point-cloud runs using explicit DTU laser, mask and plane files."""

import argparse
import csv
import json
from pathlib import Path

from ..benchmark import digest,read_cloud,save_json
from .dtu import DTUComparison,DTUReference


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--laser",type=Path,required=True)
    p.add_argument("--obs-mask",type=Path,required=True)
    p.add_argument("--ground-plane",type=Path,required=True)
    p.add_argument("--arm",nargs=4,action="append",metavar=("NAME","CLOUD","PREDICTION_JSON","FUSION_JSON"),required=True)
    p.add_argument("--baseline",required=True)
    p.add_argument("--role",choices=("train","public-evaluation"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args(argv)
    names=[arm[0] for arm in args.arm]
    if len(set(names))!=len(names) or args.baseline not in names or any(not s.isidentifier() for s in names):
        p.error("Arm names must be distinct identifiers and include --baseline")
    reference=DTUReference.read(args.laser,args.obs_mask,args.ground_plane)
    baseline=read_cloud(args.arm[names.index(args.baseline)][1])
    comparison=DTUComparison(baseline,reference,workers=args.workers)
    results={}
    flat=[]
    for name,path,pred_report,fuse_report in args.arm:
        cloud=baseline if name==args.baseline else read_cloud(path)
        meta=json.loads(Path(pred_report).read_text())
        fusion=json.loads(Path(fuse_report).read_text())
        actual=digest(path)
        if fusion.get("cloud_sha256")!=actual or fusion.get("points")!=len(cloud):
            raise ValueError(f"Cloud identity differs from its fusion report for {name}")
        scores=comparison.score(cloud)
        runtime=dict(parameters=meta.get("parameters"),device=meta.get("device"),
                     peak_cuda_allocated_bytes=meta.get("peak_cuda_allocated_bytes"),
                     inference_s=meta.get("inference_s"),fusion_s=fusion.get("fusion_s"),
                     cloud_sha256=actual)
        results[name]={"runtime":runtime,"metrics":scores}
        for row in scores["thresholds"]:
            flat.append(dict(arm=name,accuracy_mm=scores["accuracy_mm"],
                             completeness_mm=scores["completeness_mm"],overall_mm=scores["overall_mm"],
                             points=len(cloud),**runtime,**row))
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"benchmark.json",dict(dataset_role=args.role,baseline=args.baseline,runs=results))
    with (args.out/"benchmark.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


if __name__=="__main__":
    main()
