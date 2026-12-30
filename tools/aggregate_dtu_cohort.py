"""Validate sealed DTU TRAIN/DEV receipts and report a predeclared cohort."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from mvslib.benchmark import digest, save_json


THRESHOLDS = (.5, 1., 2., 4.)
DISTANCES = ("accuracy_mm", "completeness_mm", "overall_mm")
EXTRAS = (
    "prediction_points", "depth_mae_mm", "label_coverage", "parameters",
    "peak_cuda_allocated_bytes", "inference_s", "fusion_s", "scene_wall_s",
)
POLICY = ("radius_mm", "patch_mm", "strict_mean_cutoff_mm", "seed")
FIELDS = [
    *DISTANCES, *EXTRAS,
    *(f"{key}_{threshold:g}mm" for threshold in THRESHOLDS
      for key in ("f", "new", "lost", "net", "new_fraction", "lost_fraction")),
]


def _read_receipt(base, item):
    receipt = item["receipt"]
    path = base / receipt["path"]
    if digest(path) != receipt["sha256"]:
        raise ValueError(f"Score receipt digest differs for {item['scene']}")
    report = json.loads(path.read_text())
    header = dict(dataset="dtu", track="common", unit="mm", evaluator="dtu-seeded",
                  scene=item["scene"], role=item["role"])
    if (item["role"] not in {"train", "validation"}
            or any(report.get(k) != v for k,v in header.items())
            or not report.get("camera_inputs_sha256") or not report.get("evaluation_assets")):
        raise ValueError(f"Missing or incompatible TRAIN/DEV identity for {item['scene']}")
    scope = report.get("reference_scope")
    if scope is not None and (scope.get("kind") != "full_scene_evaluation"
                              or not scope.get("expected_reference_ids")
                              or scope["expected_reference_ids"] != scope.get("observed_reference_ids")):
        raise ValueError(f"Reference subset cannot enter the full-scene cohort for {item['scene']}")
    return report


def _measure(run, policy):
    m = run["metrics"]
    if (m["unit"] != "mm" or m["protocol"] != "dtu_pointcloud_seeded_python_v1"
            or any(m[k] != policy[k] for k in POLICY)):
        raise ValueError("DTU evaluator settings differ")
    population = m["completeness_population"]
    rows = m["thresholds"]
    if type(population) is not int or population < 1 or tuple(r["threshold_mm"] for r in rows) != THRESHOLDS:
        raise ValueError("Fixed-query population or thresholds differ")
    resources = run.get("resources", {})
    depth = run.get("depth_metrics", {})
    values = {**m, **resources, **depth}
    result = {k: values.get(k) for k in (*DISTANCES, *EXTRAS)}
    for row in rows:
        threshold = row["threshold_mm"]
        new, lost, net = (row[k] for k in ("new", "lost", "net"))
        if not (type(new) is type(lost) is type(net) is int and 0 <= new <= population
                and 0 <= lost <= population and new + lost <= population and net == new-lost
                and 0 <= row["f"] <= 1):
            raise ValueError("Invalid paired coverage counts")
        stats = dict(f=row["f"], new=new, lost=lost, net=net,
                     new_fraction=new/population, lost_fraction=lost/population)
        result.update({f"{key}_{threshold:g}mm":value for key,value in stats.items()})
    if any(not math.isfinite(value) for value in result.values() if value is not None):
        raise ValueError("Non-finite benchmark field")
    return result


def aggregate(manifest):
    path = Path(manifest)
    spec = json.loads(path.read_text())
    methods, scenes = spec["methods"], spec["scenes"]
    if (not methods or len(set(methods)) != len(methods) or spec["baseline"] not in methods
            or not scenes or len({s["scene"] for s in scenes}) != len(scenes)):
        raise ValueError("Declare distinct methods, scenes and a shared baseline")
    recipe = spec["common_recipe"]
    if not isinstance(recipe,dict) or not recipe:
        raise ValueError("Declare the shared input and fusion recipe")
    expected = len(methods) * len(scenes)
    rows = []
    for item in scenes:
        if item["role"] not in {"train", "validation"}:
            raise ValueError("Only previously admitted DTU TRAIN/DEV scenes may enter")
        if "receipt" in item and item.get("verified_recipe") != recipe:
            raise ValueError(f"Missing matching input and fusion recipe for {item['scene']}")
        report = _read_receipt(path.parent, item) if "receipt" in item else None
        runs = report["runs"] if report else {}
        if report and (report["baseline"] != spec["baseline"] or set(runs) - set(methods)
                       or spec["baseline"] not in runs):
            raise ValueError(f"Paired baseline or model IDs differ for {item['scene']}")
        denominator = runs[spec["baseline"]]["metrics"]["completeness_population"] if report else None
        for method in methods:
            row = dict(scene=item["scene"], role=item["role"], method=method, status="missing")
            if method in runs:
                run = runs[method]
                if (run["fusion_protocol"] != spec["fusion_protocol"]
                        or run["metrics"]["completeness_population"] != denominator
                        or run["metrics"]["reference_sha256"] != report["evaluation_assets"]):
                    raise ValueError("Fusion protocol or fixed-reference identity differs")
                row.update(_measure(run,spec["evaluation_policy"]),status="scored",
                           reference_queries=denominator,cloud_sha256=run["cloud_sha256"])
            rows.append(row)
    scored = [row for row in rows if row["status"]=="scored"]
    complete = len(scored)==expected
    macro = {}
    for method in methods:
        measured = [row for row in scored if row["method"]==method]
        fields = {key:[row[key] for row in measured if row[key] is not None] for key in FIELDS}
        macro[method] = {
            "scored_scenes": len(measured),
            "metric_scene_counts": {key:len(values) for key,values in fields.items()},
            "registered_scene_mean": {
                key:fmean(values) if complete and len(values)==len(scenes) else None
                for key,values in fields.items()
            },
        }
    return dict(cohort_sha256=digest(path),dataset="dtu",track="common",expected_cells=expected,
                scored_cells=len(scored),complete=complete,scenes=[s["scene"] for s in scenes],
                baseline=spec["baseline"],rows=rows,macro=macro)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path,required=True)
    args = p.parse_args()
    result = aggregate(args.manifest)
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"cohort.json", result)
    keys = ("scene","role","method","status","cloud_sha256","reference_queries",*FIELDS)
    with (args.out/"per-scene.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(result["rows"])
    with (args.out/"macro.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=("method","scored_scenes",*FIELDS))
        writer.writeheader()
        for name,row in result["macro"].items():
            writer.writerow(dict(method=name,scored_scenes=row["scored_scenes"],**row["registered_scene_mean"]))


if __name__ == "__main__":
    main()
