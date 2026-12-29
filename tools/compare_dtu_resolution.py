"""Export paired DTU resolution effects from independently scored receipts."""

import argparse
import csv
import json
import math
from pathlib import Path

from mvslib.benchmark import digest, save_json

THRESHOLDS = (0.5, 1, 2, 4)
POLICY = (
    "protocol", "unit", "reference_sha256", "completeness_population",
    "radius_mm", "patch_mm", "strict_mean_cutoff_mm", "seed",
)
METRICS = ("accuracy_mm", "completeness_mm", "overall_mm")
EFFECT_METRICS = (*METRICS, *(f"f_{t:g}mm" for t in THRESHOLDS))
RESOURCES = (
    "inference_s", "fusion_s", "peak_cuda_allocated_bytes", "parameters", "scene_wall_s",
)


def _load(path, asset):
    receipt = path.parent / asset["path"]
    if digest(receipt) != asset["sha256"]:
        raise ValueError(f"Score receipt SHA-256 differs for {receipt.name}")
    return json.loads(receipt.read_text())


def _thresholds(metadata):
    rows = metadata["thresholds"]
    if tuple(row["threshold_mm"] for row in rows) != THRESHOLDS:
        raise ValueError("Expected all four DTU thresholds")
    return rows


def _identity(run):
    metrics = run["metrics"]
    if metrics["protocol"] != "dtu_pointcloud_seeded_python_v1" or metrics["unit"] != "mm":
        raise ValueError("Expected seeded DTU common scoring in millimetres")
    return tuple(metrics[field] for field in POLICY)


def _run_row(run, baseline):
    metrics = run["metrics"]
    reference = baseline["metrics"]
    if _identity(run) != _identity(baseline):
        raise ValueError("Score policy or fixed-reference identity changed")
    population = reference["completeness_population"]
    if population <= 0:
        raise ValueError("Expected a positive fixed-reference population")
    row = {name: metrics[name] for name in (*METRICS, "prediction_points")}
    row.update({name: run["runtime"].get(name) for name in RESOURCES})
    for result, anchor in zip(_thresholds(metrics), _thresholds(reference), strict=True):
        threshold = result["threshold_mm"]
        new, lost, net = (result[k] for k in ("new", "lost", "net"))
        if (not all(type(v) is int for v in (new, lost, net))
                or min(new, lost) < 0 or new + lost > population or net != new - lost
                or not math.isclose(result["recall"] - anchor["recall"], net / population,
                                    abs_tol=1e-12)):
            raise ValueError("Fixed-query counts disagree with the baseline")
        row.update({f"{key}_{threshold:g}mm": result[key]
                    for key in ("precision", "recall", "f", "new", "lost", "net")})
    return row


def compare(manifest):
    path = Path(manifest)
    items = json.loads(path.read_text())["pairs"]
    scores, effects, pending = [], [], []
    seen = set()
    anchors = {}
    references = {}
    by_grid = {}
    for item in items:
        scene, model, width = (item[key] for key in ("scene", "model", "width"))
        key = scene, model, width
        if width not in (768, 1024) or key in seen:
            raise ValueError("Expected one receipt per scene, model and higher grid")
        seen.add(key)
        identity = dict(scene=scene, model=model, width=width)
        if "receipt" not in item:
            pending.append(identity)
            continue
        report = _load(path, item["receipt"])
        runs = report["runs"]
        arms = ("grid512", f"fixed{width}", f"angle{width}")
        if report["baseline"] != arms[0] or set(runs) != set(arms):
            raise ValueError("Expected grid512, fixed and equivalent-gate runs")
        anchor, fixed, angle = (runs[arm] for arm in arms)
        anchor_score = {k: v for k, v in anchor["metrics"].items() if k != "seconds"}
        anchor_identity = anchor["runtime"]["cloud_sha256"], anchor_score
        if anchors.setdefault((scene, model), anchor_identity) != anchor_identity:
            raise ValueError("The sealed 512 cloud or score changed across resolutions")
        reference = _identity(anchor)
        if references.setdefault(scene, reference) != reference:
            raise ValueError("The evaluation identity changed across models")
        if any(fixed["runtime"][name] != angle["runtime"][name]
               for name in ("inference_s", "peak_cuda_allocated_bytes", "parameters")):
            raise ValueError("Both fusion gates must reuse the same prediction resources")
        rows = [_run_row(runs[arm], anchor) for arm in arms]
        for arm, row in zip(arms, rows, strict=True):
            scores.append({**identity, "arm": arm, **row})
        base_row, fixed_row, angle_row = rows
        by_grid[key] = fixed_row, angle_row
        for field in EFFECT_METRICS:
            effects.append({**identity, "metric": field,
                            "fixed_vs_baseline": fixed_row[field] - base_row[field],
                            "grid_at_equivalent_gate": angle_row[field] - base_row[field],
                            "fixed_vs_equivalent_gate": fixed_row[field] - angle_row[field]})
    increments = []
    for scene, model, width in sorted(by_grid):
        low_key = scene, model, 768
        if width == 1024 and low_key in by_grid:
            low_fixed, low_angle = by_grid[low_key]
            high_fixed, high_angle = by_grid[scene, model, width]
            for field in EFFECT_METRICS:
                grid = high_angle[field] - low_angle[field]
                fixed = high_fixed[field] - low_fixed[field]
                increments.append(dict(scene=scene, model=model, metric=field,
                                       fixed_1024_vs_768=fixed,
                                       equivalent_1024_vs_768=grid,
                                       gate_effect_change=fixed - grid))
    return dict(scores=scores, effects=effects, increments=increments, pending=pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "resolution.json", report)
    for name in ("scores", "effects", "increments", "pending"):
        rows = report[name]
        if rows:
            with (args.out / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
