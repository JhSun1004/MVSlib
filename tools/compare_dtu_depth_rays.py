"""Compare pre-fusion depth on identical independently referenced camera rays."""

import argparse
import json
from pathlib import Path

import numpy as np

from mvslib.benchmark import digest, save_json
from mvslib.scene import read_camera

GRIDS = {512: 384, 768: 576, 1024: 768}


def _read_sealed(base, item):
    path = base / item["path"]
    if digest(path) != item["sha256"]:
        raise ValueError("Input digest differs from the ray manifest")
    return path


def _sample(depth, xy):
    """Bilinear optical-axis depth; require every contributing pixel."""
    h, w = depth.shape
    x, y = xy.T
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    result = np.full(x.shape, np.nan)
    x, y = x[valid], y[valid]
    u, v = x.astype(np.intp), y.astype(np.intp)
    upper_u, upper_v = np.minimum(u + 1, w - 1), np.minimum(v + 1, h - 1)
    dx, dy = x - u, y - v
    values = np.array([depth[v, u], depth[v, upper_u], depth[upper_v, u], depth[upper_v, upper_u]])
    weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
    good = np.isfinite(values) & (values > 0)
    sampled = (np.where(good, values, 0) * weights).sum(axis=0)
    result[valid] = np.where(np.all(good | (weights == 0), axis=0), sampled, np.nan)
    return result


def compare(manifest):
    path = Path(manifest)
    spec = json.loads(path.read_text())
    if spec["role"] not in ("train", "validation") or spec["unit"] != "mm":
        raise ValueError("Ray diagnostics require an admitted DTU TRAIN/DEV reference in mm")
    rows = []
    if not spec["views"] or len({view["ref"] for view in spec["views"]}) != len(spec["views"]):
        raise ValueError("Expected distinct nominated physical references")
    for view in spec["views"]:
        ref = view["ref"]
        rays = np.load(_read_sealed(path.parent, view["reference_rays"]), allow_pickle=False)
        if (rays.ndim != 2 or rays.shape[1] != 3 or not len(rays)
                or not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0)
                or len(np.unique(rays[:, :2], axis=0)) != len(rays)):
            raise ValueError("Expected unique finite (u512, v512, Z_mm) reference samples")
        anchor_k, anchor_t, bounds = read_camera(_read_sealed(path.parent, view["anchor_camera"]))
        errors = {}
        if set(view["grids"]) != set(map(str, GRIDS)):
            raise ValueError("Expected exactly the 512, 768 and 1024 input grids")
        for width, height in GRIDS.items():
            arm = view["grids"][str(width)]
            camera = _read_sealed(path.parent, arm["camera"])
            k, t, near_far = read_camera(camera)
            ratio = width / 512
            shift = (ratio - 1) / 2
            affine = np.array([[ratio, 0, shift], [0, ratio, shift], [0, 0, 1]])
            if not (np.allclose(k, affine @ anchor_k, atol=1e-7, rtol=0)
                    and np.array_equal(t, anchor_t) and near_far == bounds):
                raise ValueError(f"Camera-ray or depth-range identity changed at reference {ref}")
            prediction = _read_sealed(path.parent, arm["prediction"])
            with np.load(prediction, allow_pickle=False) as archive:
                depth = archive["z_mm"]
            if depth.shape != (height, width):
                raise ValueError(f"Depth shape differs from the camera grid at reference {ref}")
            z = _sample(depth, ratio * rays[:, :2] + shift)
            errors[width] = np.abs(z - rays[:, 2])
        shared = np.logical_and.reduce([np.isfinite(e) for e in errors.values()])
        for width, error in errors.items():
            paired = error[shared]
            rows.append(dict(ref=ref, width=width, reference_rays=len(rays),
                             valid_rays=int(np.isfinite(error).sum()), paired_rays=len(paired),
                             mae_mm=float(paired.mean()) if len(paired) else None,
                             median_mm=float(np.median(paired)) if len(paired) else None,
                             p95_mm=float(np.quantile(paired, 0.95)) if len(paired) else None))
    return dict(protocol="dtu_independent_same_ray_depth_diagnostic_v1",
                reference_protocol=spec["reference_protocol"], unit=spec["unit"],
                scene=spec["scene"], model=spec["model"], manifest_sha256=digest(path), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.out, compare(args.manifest))


if __name__ == "__main__":
    main()
