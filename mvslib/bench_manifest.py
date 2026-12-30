"""Evaluate or collect scores for a fixed calibrated benchmark manifest."""

import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

from .benchmark import digest, read_cloud, save_json
from .neural.dtu import DTUComparison, DTUReference
from .neural.evaluation import point_metrics
from .neural.plugins import load_plugins
from .neural.registry import register, resolve
from .query_coverage import coverage_prefix, refusion_delta
from .scene import UNIT_TO_METRES

_DATASETS = {"dtu", "tanks-and-temples", "eth3d", "calibrated", "blendedmvs", "industrial", "d405", "scannet"}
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
        severe_mm=cfg.get("severe_mm",20.),
    )


@register("evaluator","dtu-seeded")
def _dtu(base, cfg, baseline, unit):
    if unit!="mm":
        raise ValueError("DTU seeded scoring requires millimetre clouds")
    keys=("laser","observations","plane")
    reference=DTUReference.read(*[_asset(base,cfg[k])[0] for k in keys])
    comp=DTUComparison(baseline,reference,workers=cfg.get("workers",1))
    return reference.sha256,comp.score


def _read_manifest(path):
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            if exc.name != "yaml":
                raise
            raise ValueError("Install '.[yaml]' to use YAML benchmark manifests") from exc
        contents = yaml.safe_load(path.read_text())
    else:
        contents = json.loads(path.read_text())
    if not isinstance(contents, dict):
        raise ValueError("A benchmark manifest must be a mapping")
    return contents


def _reference_scope(value):
    expected = value["expected_reference_ids"]
    observed = value["observed_reference_ids"]
    if any(not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
           or len(set(ids)) != len(ids) for ids in (expected, observed)):
        raise ValueError("Reference scope requires distinct, ordered physical camera IDs")
    observed_ids = set(observed)
    if [i for i in expected if i in observed_ids] != observed:
        raise ValueError("Observed references must be an ordered subset of the full scene")
    return dict(kind="full_scene_evaluation" if expected == observed else "reference_subset_diagnostic",
                expected_reference_ids=expected, observed_reference_ids=observed)


def run_manifest(manifest, *, plugins=None, expected_arms=None):
    path=Path(manifest)
    cfg=_read_manifest(path)
    dataset,role,track=cfg["dataset"],cfg["role"],cfg["track"]
    if dataset not in _DATASETS or role not in _MAX_ROLES or track not in {"common","author","official-receipt","limited"}:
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
    if expected_arms is not None and (len(expected_arms) != len(arms) or set(expected_arms) != set(arms)):
        raise ValueError("--models must match the manifest arm IDs")
    if track=="limited" and not cfg.get("view_budget_description"):
        raise ValueError("Limited-view and industrial comparisons require a declared view budget")
    assets={}
    protocols={}
    input_profiles={}
    for name,row in arms.items():
        if row["frame"]!=frame or row["unit"]!=unit:
            raise ValueError(f"Explicit frame/unit mismatch in {name}")
        protocol=row["fusion_protocol"]
        if not isinstance(protocol,str) or not protocol.strip():
            raise ValueError(f"Missing fusion provenance in {name}")
        protocols[name]=protocol
        assets[name]=_asset(path.parent,row["cloud"])
        if "input_profile" in row:
            profile = row["input_profile"]
            if (not isinstance(profile, dict) or set(profile) != {"raster_wh", "source_views"}
                    or not isinstance(profile["raster_wh"], list) or len(profile["raster_wh"]) != 2
                    or any(type(v) is not int or v < 1 for v in (*profile["raster_wh"], profile["source_views"]))):
                raise ValueError("An input profile needs positive raster width, height and source count")
            input_profiles[name] = profile
    inputs_sha=None
    if track in {"common","limited"}:
        if len(set(protocols.values()))!=1:
            raise ValueError("Common-track arms must use the same fusion protocol")
        if input_profiles and (len(input_profiles) != len(arms)
                               or any(profile != input_profiles[baseline] for profile in input_profiles.values())):
            raise ValueError("Common-track input profiles must cover every arm and agree")
        _,inputs_sha=_asset(path.parent,cfg["camera_inputs"])
        for name,row in arms.items():
            if row.get("camera_inputs_sha256")!=inputs_sha:
                raise ValueError(f"Common-track camera or view manifest differs for {name}")
    report=dict(dataset=dataset,scene=cfg["scene"],frame=frame,unit=unit,role=role,track=track,
                manifest_sha256=digest(path),camera_inputs_sha256=inputs_sha,
                plugin_sources=plugins or {},baseline=baseline,runs={})
    if "reference_scope" in cfg:
        scope = _reference_scope(cfg["reference_scope"])
        if track == "official-receipt" and scope["kind"] != "full_scene_evaluation":
            raise ValueError("A reference subset cannot be registered as an official scene receipt")
        report["reference_scope"] = scope
    if track=="limited":
        report["view_budget_description"] = cfg["view_budget_description"]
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
        record = dict(cloud_sha256=sha,fusion_protocol=protocols[name],metrics=score(points))
        if name in input_profiles:
            record["input_profile"] = input_profiles[name]
        if "resources" in arms[name]:
            receipt, receipt_sha = _asset(path.parent, arms[name]["resources"])
            record["resources"] = _resources(json.loads(receipt.read_text()), sha)
            record["resource_receipt_sha256"] = receipt_sha
        if "depth_metrics" in arms[name]:
            receipt, receipt_sha = _asset(path.parent, arms[name]["depth_metrics"])
            depth = json.loads(receipt.read_text())
            if depth.get("cloud_sha256") != sha or not depth.get("depth_reference_sha256"):
                raise ValueError("Depth diagnostics require a bound cloud and depth-reference identity")
            mae, coverage = depth.get("depth_mae_mm"), depth.get("label_coverage")
            if ((mae is not None and (type(mae) not in (int,float) or not math.isfinite(mae) or mae < 0))
                    or type(coverage) not in (int,float) or not 0 <= coverage <= 1):
                raise ValueError("Invalid depth MAE or aligned label coverage")
            record["depth_metrics"] = dict(depth_mae_mm=mae,label_coverage=coverage,
                                          depth_reference_sha256=depth["depth_reference_sha256"])
            record["depth_receipt_sha256"] = receipt_sha
        report["runs"][name] = record
    _add_query_support(report, arms, path.parent)
    return report


_RESOURCE_KEYS = ("parameters","counted_flops","peak_cuda_allocated_bytes","inference_s",
                  "reference_count","mean_reference_inference_s","fusion_s","scene_wall_s",
                  "preprocess_s","evaluator_wall_s","end_to_end_with_evaluation_s")


def _resources(receipt, cloud_sha):
    if receipt.get("cloud_sha256") != cloud_sha:
        raise ValueError("Resource report does not identify the scored cloud")
    result = {key:receipt.get(key) for key in _RESOURCE_KEYS}
    if any(value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value < 0)
           for value in result.values()):
        raise ValueError("Resource measurements must be finite nonnegative numbers")
    count = result["reference_count"]
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("Reference count must be a positive integer")
    if count is not None and result["inference_s"] is not None:
        mean = result["inference_s"] / count
        supplied = result["mean_reference_inference_s"]
        if supplied is not None and not math.isclose(supplied, mean, rel_tol=1e-6):
            raise ValueError("Mean inference time disagrees with the reference count")
        result["mean_reference_inference_s"] = mean
    if result["counted_flops"] is not None:
        profile = receipt.get("flops_profile")
        if not isinstance(profile,dict) or not profile.get("method") or profile.get("reference") is None:
            raise ValueError("FLOPs require a named counting method and input reference")
        result["flops_profile"] = profile
    if "recurrent" in receipt:
        item = receipt["recurrent"]
        if (not isinstance(item, dict) or set(item) != {"iterations_per_stage", "passes_per_reference"}
                or not isinstance(item["iterations_per_stage"], list) or not item["iterations_per_stage"]
                or any(type(v) is not int or v < 1 for v in item["iterations_per_stage"])
                or type(item["passes_per_reference"]) is not int or item["passes_per_reference"] < 1):
            raise ValueError("Recurrent profiles require positive stage counts and passes per reference")
        result["recurrent"] = dict(**item, updates_per_reference=
                                   sum(item["iterations_per_stage"]) * item["passes_per_reference"])
    return result


def _add_query_support(report, arms, directory):
    declared = {name for name, row in arms.items() if "query_support" in row}
    if not declared:
        return
    baseline = report["baseline"]
    if baseline not in declared:
        raise ValueError("Paired query support requires a baseline support receipt")

    def load(name):
        path, sha = _asset(directory, arms[name]["query_support"])
        item = json.loads(path.read_text())
        expected = report["runs"][name]["cloud_sha256"]
        if (item.get("cloud_sha256") != expected or item.get("evaluation_assets") != report["evaluation_assets"]
                or item.get("camera_inputs_sha256") != report["camera_inputs_sha256"]):
            raise ValueError("Query support receipt differs from the cloud, evaluation or camera identity")
        population, limit, mode = (item.get(k) for k in ("query_population_sha256", "threshold_mm", "support_mode"))
        if (not isinstance(population, str) or not re.fullmatch(r"[0-9a-f]{64}", population)
                or type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0
                or mode not in {"projected_ray", "fused_point_provenance"}):
            raise ValueError("Declare a fixed query population, positive tolerance and support semantics")
        source, _ = _asset(path.parent, item["support"])
        if source.suffix != ".npy":
            raise ValueError("Query support must use a Boolean NPY file")
        support = np.load(source, allow_pickle=False)
        return item, path.parent, sha, support, (population, limit, mode)

    first, first_dir, first_sha, matrix, identity = load(baseline)
    order = first["reference_ids"]
    scope = report.get("reference_scope")
    if scope is not None and order != scope["observed_reference_ids"]:
        raise ValueError("Query support order differs from the observed reference scope")
    scores = coverage_prefix(matrix, order)
    before = matrix.any(axis=0)
    del matrix
    report["runs"][baseline]["query_support"] = dict(receipt_sha256=first_sha, **scores)
    _add_refusions(report, baseline, first, first_dir)
    for name in arms:
        if name == baseline or name not in declared:
            continue
        item, receipt_dir, sha, matrix, tag = load(name)
        if (report["track"] == "author" and
                (report["runs"][name].get("input_profile") is None
                 or report["runs"][name].get("input_profile") != report["runs"][baseline].get("input_profile")
                 or report["runs"][name]["fusion_protocol"] != report["runs"][baseline]["fusion_protocol"])):
            raise ValueError("Author paired support requires matching declared rasters, source count and fusion")
        if tag != identity or item["reference_ids"] != order:
            raise ValueError("Paired coverage requires the same query identity, threshold, mode and reference order")
        scores = coverage_prefix(matrix, order, baseline=before)
        report["runs"][name]["query_support"] = dict(receipt_sha256=sha, **scores)
        _add_refusions(report, name, item, receipt_dir)
    report["query_support_protocol"] = dict(query_population_sha256=identity[0],
                                            threshold_mm=identity[1], support_mode=identity[2],
                                            physical_reference_order=order)


def _add_refusions(report, name, item, directory):
    if "refusion_study" not in item:
        return
    study_path, study_sha = _asset(directory, item["refusion_study"])
    spec = json.loads(study_path.read_text())
    order, run = item["reference_ids"], report["runs"][name]
    fields = ("cloud_sha256", "evaluation_assets", "query_population_sha256", "threshold_mm")
    if any(spec.get(key) != item[key] for key in fields):
        raise ValueError("Re-fusion study must share the exact full cloud and query semantics")
    full_path, _ = _asset(study_path.parent, spec["full_coverage"])
    if len(order) < 2 or full_path.suffix != ".npy":
        raise ValueError("Re-fusion requires two or more references and Boolean coverage NPY")
    full = np.load(full_path, allow_pickle=False)
    if full.shape != (run["query_support"]["population"],):
        raise ValueError("Full-cloud coverage must share the ordered query count")
    results = {}
    for variant in spec["reruns"]:
        omitted = variant["removed_reference"]
        if type(omitted) is not int or omitted not in order or omitted in results:
            raise ValueError("Expected a unique omitted physical reference per re-fusion")
        receipt, receipt_sha = _asset(study_path.parent, variant["run_receipt"])
        info = json.loads(receipt.read_text())
        _, cloud_sha = _asset(receipt.parent, info["cloud"])
        expected = dict(mode="refusion", parent_cloud_sha256=run["cloud_sha256"],
                        fusion_protocol=run["fusion_protocol"],
                        reference_ids=[i for i in order if i != omitted])
        if any(info.get(key) != value for key, value in expected.items()):
            raise ValueError("Re-fusion receipt differs from the named intervention")
        source_policy = info.get("removed_reference_as_source")
        graph_sha = info.get("source_graph_sha256")
        if (source_policy not in {"excluded", "retained"} or not isinstance(graph_sha, str)
                or re.fullmatch(r"[0-9a-f]{64}", graph_sha) is None):
            raise ValueError("Re-fusion requires a source policy and ordered support graph identity")
        coverage, _ = _asset(study_path.parent, variant["coverage"])
        if coverage.suffix != ".npy":
            raise ValueError("Re-fusion coverage must use a Boolean NPY file")
        marginal = refusion_delta(full, np.load(coverage, allow_pickle=False))
        results[omitted] = dict(**marginal, cloud_sha256=cloud_sha, receipt_sha256=receipt_sha,
                                removed_reference_as_source=source_policy, source_graph_sha256=graph_sha)
    run["refusion_marginals"] = dict(study_sha256=study_sha, by_removed_reference=results)


def _score_rows(report):
    for name, run in report["runs"].items():
        if "metrics" not in run:
            continue
        metrics = run["metrics"]
        values = {key:metrics[key] for key in ("accuracy_mm","completeness_mm","overall_mm")}
        values.update({key:metrics.get(key) for key in ("severe_distance_mm","severe_predicted","severe_predicted_fraction")})
        resources = {key:run.get("resources",{}).get(key) for key in _RESOURCE_KEYS}
        recurrent = run.get("resources",{}).get("recurrent", {})
        resources["recurrent_updates_per_reference"] = recurrent.get("updates_per_reference")
        depth = {key:run.get("depth_metrics",{}).get(key) for key in ("depth_mae_mm","label_coverage")}
        profile = run.get("input_profile", {})
        width, height = profile.get("raster_wh", (None, None))
        for row in metrics["thresholds"]:
            yield dict(arm=name, reference_scope=report.get("reference_scope", {}).get("kind"),
                       fusion_protocol=run["fusion_protocol"], raster_width=width,
                       raster_height=height, source_views=profile.get("source_views"),
                       **values,**depth,**resources,**row)


def _write_tables(out, report):
    rows = list(_score_rows(report))
    if not rows:
        return
    with (out/"benchmark.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ("arm","fusion_protocol","raster_width","raster_height","source_views",
            "threshold_mm","accuracy_mm","completeness_mm","overall_mm","precision","recall","f")
    header = ("Method","Fusion","Width","Height","Sources",
              "Threshold mm","Acc. mm","Comp. mm","Overall mm","Precision","Recall","F-score")
    numbers = [[f"{row[key]:.6g}" if isinstance(row[key],float) else ("" if row[key] is None else str(row[key])) for key in keys] for row in rows]
    md = ["| "+" | ".join(header)+" |", "| "+" | ".join(["---"]*len(header))+" |"]
    md.extend("| "+" | ".join(row)+" |" for row in numbers)
    caption = f"Track `{report['track']}`, dataset `{report['dataset']}`, role `{report['role']}`"
    if "reference_scope" in report:
        caption += f", reference scope `{report['reference_scope']['kind']}`"
    (out/"benchmark.md").write_text(caption+"\n\n"+"\n".join(md)+"\n")
    latex_rows = [header,*numbers]
    tex = ["% "+caption, r"\begin{tabular}{llrrrrrrrrrr}"]
    tex.extend(" & ".join(cell.replace("_",r"\_") for cell in row)+r" \\" for row in latex_rows)
    (out/"benchmark.tex").write_text("\n".join([*tex,r"\end{tabular}"])+"\n")
    prefixes = [dict(arm=name, step=step, **row) for name,run in report["runs"].items()
                for step,row in enumerate(run.get("query_support", {}).get("prefix", []), 1)]
    if prefixes:
        with (out/"query_coverage.csv").open("x",newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(prefixes[0]))
            writer.writeheader()
            writer.writerows(prefixes)


def main(argv=None, *, expected_arms=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--plugin",action="append",default=[])
    parser.add_argument("--plugin-lock",type=Path)
    args=parser.parse_args(argv)
    report=run_manifest(args.manifest,plugins=load_plugins(args.plugin,lock=args.plugin_lock),
                        expected_arms=expected_arms)
    args.out.mkdir(parents=True,exist_ok=False)
    save_json(args.out/"benchmark.json",report)
    _write_tables(args.out, report)


if __name__=="__main__":
    main()
