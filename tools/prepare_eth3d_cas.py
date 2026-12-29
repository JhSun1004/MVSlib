"""Convert calibrated ETH3D DEV inputs for the CasMVSNet author route."""
import argparse
from pathlib import Path

import numpy as np

from mvslib.benchmark import digest, read_cloud, save_json, write_ply
from mvslib.scene import read_camera, read_pairs


def camera_to_mm(k, t, bounds, scale_xy):
    lo, hi = map(float, bounds)
    if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
        raise ValueError("The source camera must supply finite near/far in metres")
    sx, sy = scale_xy
    center = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    shifted = t.copy()
    shifted[:3, 3] *= 1000
    return center @ k, shifted, 1000*lo, 1000*(hi-lo)/(191*1.06)


def prepare(source, out):
    import cv2
    pair_file = source / "pair.txt"
    pairs = read_pairs(pair_file)
    if any(len(src) != 4 or len(set(src)) != 4 or ref in src or not set(src) <= pairs.keys()
           for ref, src in pairs.items()):
        raise ValueError("Expected four distinct frozen sources among the calibrated views")
    attrs = source / "adapter_manifest.json"
    manifest_sha256 = digest(attrs)
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    (out / "cams").mkdir()
    (out / "pair.txt").write_bytes(pair_file.read_bytes())
    rows = {}
    size = (768, 512)
    fmt = lambda mat: "\n".join(" ".join(format(v, ".12g") for v in r) for r in mat)
    for i, neighbors in pairs.items():
        camera = source / "cams" / f"{i:08d}_cam.txt"
        rgb = source / "images" / f"{i:08d}.jpg"
        img = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(rgb)
        h, w = img.shape[:2]
        k, t, bounds = read_camera(camera)
        k, t, lo, step = camera_to_mm(k, t, bounds, (size[0]/w, size[1]/h))
        new_cam = out / "cams" / camera.name
        new_rgb = out / "images" / f"{i:08d}.png"
        new_cam.write_text(f"extrinsic\n{fmt(t)}\n\nintrinsic\n{fmt(k)}\n\n{lo:.12g} {step:.12g}\n")
        if not cv2.imwrite(str(new_rgb), cv2.resize(img, size, interpolation=cv2.INTER_AREA)):
            raise OSError(new_rgb)
        rows[i] = dict(near_m=float(bounds[0]),far_m=float(bounds[1]),sources=neighbors,
                       rgb_sha256=digest(rgb),input_camera_sha256=digest(camera),
                       output_rgb_sha256=digest(new_rgb),output_camera_sha256=digest(new_cam))
    save_json(out/"preparation.json", dict(dataset="ETH3D high-resolution multi-view training",
              role="development", source_unit="m", model_unit="mm", raster=size,
              world_to_camera=True, depth_count=192, interval_scale=1.06,
              depth_origin="frozen COLMAP sparse supervision-free near/far",
              adapter_manifest_sha256=manifest_sha256, pair_sha256=digest(pair_file),
              laser_read=False, views=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="operation", required=True)
    for op in ("prepare", "cloud-m"):
        arg = sp.add_parser(op)
        arg.add_argument("source",type=Path)
        arg.add_argument("output",type=Path)
    a = p.parse_args()
    if a.operation == "prepare":
        prepare(a.source,a.output)
    else:
        if a.output.exists():
            raise FileExistsError(a.output)
        x, rgb = read_cloud(a.source, colors=True)
        write_ply(a.output, x/1000., rgb.astype(np.float64)/255.)
        save_json(a.output.with_suffix(".json"), dict(source_sha256=digest(a.source),
                  evaluator_cloud_sha256=digest(a.output), unit="m", points=len(x)))


if __name__ == "__main__":
    main()
