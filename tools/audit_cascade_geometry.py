"""Audit CasMVSNet search geometry without loading weights or reference ground truth."""

import argparse
import json
from pathlib import Path

import numpy as np

from mvslib.benchmark import digest
from mvslib.scene import read_camera, read_pairs


def depth_grids(near, far, count):
    """Return ascending grids with identical endpoints and candidate count."""
    return {
        "linear": np.linspace(near, far, count),
        "inverse": 1 / np.linspace(1 / near, 1 / far, count),
    }


def projected_steps(ref, src, rays, depths, width, height):
    """Measure adjacent source-image displacement for mutually projectable slots."""
    _, ref_pose, _ = ref
    intrinsics, src_pose, _ = src
    relative = src_pose @ np.linalg.inv(ref_pose)
    xyz = (rays @ relative[:3, :3].T)[:, None] * depths[None, :, None]
    xyz += relative[None, None, :3, 3]
    image = xyz @ intrinsics.T
    positive = xyz[..., 2] > 0
    uv = image[..., :2] / np.where(positive, image[..., 2], np.nan)[..., None]
    inside = positive & (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1)
    inside &= (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1)
    step = np.linalg.norm(np.diff(uv, axis=1), axis=-1)
    return step, inside[:, 1:] & inside[:, :-1]


def quantiles(values):
    x = np.asarray(values)
    return np.percentile(x, [5, 50, 95]).tolist() if x.size else None


def audit(scene, prediction):
    run = json.loads((prediction / "run.json").read_text())
    config = json.loads((prediction / "config.json").read_text())
    if run["model"] != "casmvsnet" or config["data"]["unit"] != "mm":
        raise ValueError("Expected a CasMVSNet author run with millimetre camera metadata")
    inputs = json.loads((prediction / "inputs.json").read_text())
    pairs = read_pairs(scene / "pair.txt")
    views = {v["ref"]: v for v in run["views"]}
    if len(views) != len(pairs) or set(views) != set(pairs) or not run["full_scene"]:
        raise ValueError("Expected one complete prediction per reference camera")
    cameras = {}
    camera_files = {i: f"cams/{i:08d}_cam.txt" for i in pairs}
    for path in ["pair.txt", *camera_files.values()]:
        if digest(scene / path) != inputs[path]:
            raise ValueError(f"Camera manifest mismatch: {path}")
    for i, path in camera_files.items():
        cameras[i] = read_camera(scene / path)
    rows, steps = [], {"linear": [[], [], []], "inverse": [[], [], []]}
    shapes = {tuple(v["rgb_shape"][-2:]) for v in views.values() if "rgb_shape" in v}
    if len(shapes) != 1:
        raise ValueError("Expected one recorded output raster")
    height, width = shapes.pop()
    y, x = np.meshgrid(np.linspace(0, height - 1, 5), np.linspace(0, width - 1, 7), indexing="ij")
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=-1)
    data = config["data"]
    for i, available in pairs.items():
        sources = available[:data["sources"]]
        if list(sources) != views[i]["sources"]:
            raise ValueError("Prediction source order differs from the calibrated scene")
        k, _, tail = cameras[i]
        near, step = map(float, tail[:2])
        count = int(float(tail[2])) if len(tail) >= 3 else data["depth_count"]
        scale = data["interval_scale"]
        far = float(tail[3]) if len(tail) == 4 and scale == 1 else near + step * scale * (count - 1)
        if not 0 < near < far:
            raise ValueError("Expected positive ordered depth bounds")
        base_step = (far - near) / 192
        grids = depth_grids(near, far, 48)
        xyz_rays = pixels @ np.linalg.inv(k).T
        records = {name: [] for name in grids}
        baseline = []
        for j in sources:
            rel = cameras[j][1] @ np.linalg.inv(cameras[i][1])
            baseline.append(float(np.linalg.norm(rel[:3, 3])))
            for name, depths in grids.items():
                disp, eligible = projected_steps(cameras[i], cameras[j], xyz_rays, depths, width, height)
                # Three common physical-depth bins, not three slot-index bins.
                center = ((depths[1:] + depths[:-1]) / 2 - near) / (far - near)
                for band in range(3):
                    keep = (center >= band / 3) & (center < (band + 1) / 3)
                    sample = disp[eligible & keep]
                    records[name].append(len(sample))
                    steps[name][band].extend(sample.tolist())
        with np.load(prediction / f"{i:08d}.npz", allow_pickle=False) as cache:
            depth = cache["z_mm"]
        if depth.shape != (height, width) or not np.isfinite(depth).all():
            raise ValueError(f"Invalid final cache for reference {i}")
        rows.append(dict(ref=i, width=width, height=height, near_mm=near, far_mm=far,
                         baseline_mm=baseline, stage2_halfwidth_mm=32 * base_step,
                         stage2_lower_bound_mm=near - 32 * base_step,
                         stage3_halfwidth_mm=4 * base_step,
                         final_nonpositive=int((depth <= 0).sum()),
                         final_positive_below_input_near=int(((depth > 0) & (depth < near)).sum()),
                         final_above_input_far=int((depth > far).sum()),
                         projectable_intervals_by_source_band=records))
    result = dict(raster_wh=[width, height], references=rows,
                  possible_stage2_cross_zero_refs=sum(r["stage2_lower_bound_mm"] <= 0 for r in rows),
                  range_ratio_p05_p50_p95=quantiles([r["far_mm"] / r["near_mm"] for r in rows]),
                  baseline_mm_p05_p50_p95=quantiles([b for r in rows for b in r["baseline_mm"]]),
                  sampling_px={name: [dict(eligible_intervals=len(x), p05_p50_p95=quantiles(x))
                                      for x in bands] for name, bands in steps.items()},
                  inputs_sha256=digest(prediction / "inputs.json"))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--prediction", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(audit(args.scene, args.prediction), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
