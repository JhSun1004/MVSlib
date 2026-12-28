"""Evaluate or collect scores for a fixed calibrated benchmark manifest."""

import argparse
import csv
import json
from pathlib import Path

from .benchmark import digest, read_cloud, save_json
from .neural.dtu import DTUComparison, DTUReference
from .neural.evaluation import point_metrics
from .neural.plugins import load_plugins
from .neural.registry import register, resolve
from .scene import UNIT_TO_METRES

_DATASETS = {"dtu", "tanks-and-temples", "eth3d", "calibrated"}
_MAX_ROLES = {"synthetic", "train", "validation", "evaluation"}


def _asset(base, descriptor):
    if not isinstance(descriptor,dict) or set(descriptor)!={"path","sha256"}:
        raise ValueError("Each local asset needs path and sha256")
    path = base/descriptor["path"]
    actual = digest(path)
    if actual != descriptor["sha256"]:
        raise ValueError(f"Asset identity differs for {path.name}")
    return path,actual


@register("evaluator","aligned")
def _aligned(base, cfg, baseline, unit):
    ref, sha = _asset(base,cfg["reference"])
    reference=read_cloud(ref)
    thresholds=cfg.get("thresholds_mm",(.5,1,2,4))
    return {"reference":sha}, lambda cloud:point_metrics(
        cloud,reference,baseline=baseline,unit=unit,thresholds_mm=thresholds,
    )


@register("evaluator","dtu-seeded")
def _dtu(base, cfg, baseline, unit):
    if unit!="mm":
        raise ValueError("DTU seeded scoring requires millimetre clouds")
    keys=("laser","observations","plane")
    reference=DTUReference.read(*[_asset(base,cfg[k])[0] for k in keys])
    comp=DTUComparison(baseline,reference,workers=cfg.get("workers",1))
    return reference.sha256,comp.score


def run_manifest(manifest, *, plugins=None):
    path=Path(manifest)
    cfg=json.loads(path.read_text())
    dataset,role,track=cfg["dataset"],cfg["role"],cfg["track"]
    if dataset not in _DATASETS or role not in _MAX_ROLES or track not in {"common","author","official-receipt"}:
        raise ValueError("Declare a supported dataset, role and track")
    if track=="official-receipt" and (role!="evaluation" or dataset=="calibrated"):
        raise ValueError("Official receipts are only accepted for designated public benchmark evaluation")
    frame,unit=cfg["frame"],cfg["unit"]
    if not isinstance(frame,str) or not frame.strip() or unit not in UNIT_TO_METRES:
        raise ValueError("Declare the aligned world frame and metric unit")
    if not isinstance(cfg["scene"],str) or not cfg["scene"].strip():
        raise ValueError("Supply a stable scene identifier")
    arms=cfg["arms"]
    baseline=cfg.get("baseline")
    if (not isinstance(arms,dict) or not arms or any(not k.isidentifier() for k in arms)
            or (track!="official-receipt" and baseline not in arms)):
        raise ValueError("Declare named arms and a fixed baseline for paired results")
    assets={}
    protocols={}
    for name,row in arms.items():
        if row["frame"]!=frame or row["unit"]!=unit:
            raise ValueError(f"Explicit frame/unit mismatch in {name}")
        protocol=row["fusion_protocol"]
        if not isinstance(protocol,str) or not protocol.strip():
            raise ValueError(f"Missing fusion provenance in {name}")
        protocols[name]=protocol
        assets[name]=_asset(path.parent,row["cloud"])
    inputs_sha=None
    if track=="common":
        if len(set(protocols.values()))!=1:
            raise ValueError("Common-track arms must use the same fusion protocol")
        _,inputs_sha=_asset(path.parent,cfg["camera_inputs"])
        for name,row in arms.items():
            if row.get("camera_inputs_sha256")!=inputs_sha:
                raise ValueError(f"Common-track camera or view manifest differs for {name}")
    report=dict(dataset=dataset,scene=cfg["scene"],frame=frame,unit=unit,role=role,track=track,
                manifest_sha256=digest(path),camera_inputs_sha256=inputs_sha,
                plugin_sources=plugins or {},baseline=baseline,runs={})
    if track=="official-receipt":
        for name,row in arms.items():
            receipt,sha=_asset(path.parent,row["receipt"])
            contents=json.loads(receipt.read_text())
            expected=dict(dataset=dataset,scene=cfg["scene"],cloud_sha256=assets[name][1])
            if any(contents.get(k)!=v for k,v in expected.items()) or not contents.get("evaluator_revision"):
                raise ValueError(f"Receipt identity or evaluator version differs for {name}")
            report["runs"][name]=dict(fusion_protocol=protocols[name],receipt_sha256=sha,
                                      source="external_receipt",result=contents)
        return report
    evaluator=cfg["evaluator"]
    if evaluator=="dtu-seeded" and dataset!="dtu":
        raise ValueError("DTU laser evaluation requires a DTU manifest")
    base_cloud=read_cloud(assets[baseline][0])
    inputs,score=resolve("evaluator",evaluator)(path.parent,cfg["evaluation"],base_cloud,unit)
    report.update(evaluator=evaluator,evaluation_assets=inputs)
    for name,(cloud,sha) in assets.items():
        if name==baseline:
            points=base_cloud
        else:
            points=read_cloud(cloud)
        report["runs"][name]=dict(cloud_sha256=sha,fusion_protocol=protocols[name],
                                  metrics=score(points))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--plugin",action="append",default=[])
    parser.add_argument("--plugin-lock",type=Path)
    args=parser.parse_args(argv)
    report=run_manifest(args.manifest,plugins=load_plugins(args.plugin,lock=args.plugin_lock))
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"benchmark.json",report)
    rows=[dict(arm=name,accuracy_mm=run["metrics"]["accuracy_mm"],
               completeness_mm=run["metrics"]["completeness_mm"],**row)
          for name,run in report["runs"].items() if "metrics" in run
          for row in run["metrics"]["thresholds"]]
    if rows:
        with (args.out/"benchmark.csv").open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
