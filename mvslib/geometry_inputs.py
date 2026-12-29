"""Inspect calibrated camera and sparse geometry identities without using labels."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .benchmark import digest, read_cloud
from .scene import UNIT_TO_METRES, View, project, read_camera, read_pairs


def scene_identity(root):
    root = Path(root)
    pair_file = root / "pair.txt"
    pairs = read_pairs(pair_file)
    views = {}
    for ref, sources in pairs.items():
        stem = f"{ref:08d}"
        images = [path for ext in ("jpg", "jpeg", "png")
                  if (path := root / "images" / f"{stem}.{ext}").is_file()]
        if len(images) != 1:
            raise ValueError(f"Need exactly one RGB file for camera {ref}")
        camera = root / "cams" / f"{stem}_cam.txt"
        read_camera(camera)
        with Image.open(images[0]) as image:
            size = list(image.size)
        views[str(ref)] = dict(rgb_sha256=digest(images[0]), camera_sha256=digest(camera),
                               image_size=size, sources=sources)
    return dict(pair_sha256=digest(pair_file), views=views)


def inspect_sparse_geometry(root, manifest, *, unit):
    """Return XYZ identity and visible camera-Z ranges in the declared scene unit."""
    manifest = Path(manifest)
    cfg = json.loads(manifest.read_text())
    if (cfg.get("schema") != 1 or cfg.get("frame") != "scene_world"
            or cfg.get("unit") != unit or unit not in UNIT_TO_METRES
            or cfg.get("role") != "inference_prior"):
        raise ValueError("Expected schema 1, scene_world, inference_prior and the explicit scene unit")
    identity = scene_identity(root)
    if cfg.get("camera_inputs") != identity:
        raise ValueError("Sparse geometry camera binding differs from the scene")
    asset = cfg["cloud"]
    path = manifest.parent / asset["path"]
    sha = digest(path)
    if sha != asset["sha256"]:
        raise ValueError("Sparse cloud digest differs from its manifest")
    points = read_cloud(path)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or points.dtype.kind not in "fiu" or not np.isfinite(points).all()):
        raise ValueError("Sparse geometry must contain a finite, nonempty N×3 XYZ array")
    summary = {}
    for ref, row in identity["views"].items():
        k, t, _ = read_camera(Path(root) / "cams" / f"{int(ref):08d}_cam.txt")
        w, h = row["image_size"]
        _, z, visible = project(View(np.empty((h, w, 0)), k, t), points)
        summary[ref] = dict(visible_points=int(visible.sum()),
                            z_range=[float(z[visible].min()), float(z[visible].max())]
                            if visible.any() else None)
    return dict(schema=1, frame="scene_world", unit=unit, role="inference_prior",
                manifest_sha256=digest(manifest), cloud_sha256=sha, point_count=len(points),
                camera_inputs=identity, per_view=summary)


def deployment_normal_hashes(root, directory, manifest, refs, *, check_values=True):
    """Bind deployment normals to the encoded files, RGB raster and calibration."""
    directory, manifest = Path(directory), Path(manifest)
    cfg = json.loads(manifest.read_text())
    if (cfg.get("schema") != 1 or cfg.get("role") != "deployment_prediction"
            or cfg.get("encoding") != "camera_xyz_chw_01"
            or not isinstance(cfg.get("producer"), str) or not cfg["producer"].strip()
            or not isinstance(cfg.get("weights_sha256"), str)
            or len(cfg["weights_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in cfg["weights_sha256"])):
        raise ValueError("Expected deployment normal provenance and camera_xyz_chw_01 encoding")
    identity = scene_identity(root)
    if cfg.get("camera_inputs") != identity:
        raise ValueError("Deployment normal RGB, camera or pair identity differs")
    hashes = {}
    for ref in refs:
        key = str(ref)
        path = directory / f"{ref:08d}.npy"
        sha = digest(path)
        if sha != cfg["normals"][key]:
            raise ValueError(f"Normal file digest differs for physical reference {ref}")
        if check_values:
            w, h = identity["views"][key]["image_size"]
            values = np.load(path, allow_pickle=False)
            if (values.shape != (3, h, w) or values.dtype.kind not in "fiu"
                    or not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all()):
                raise ValueError(f"Invalid deployment normal values for physical reference {ref}")
        hashes[key] = sha
    return hashes
