"""Prepare an undistorted COLMAP dense workspace from fixed calibrated cameras."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from mvslib.geometry_inputs import inspect_sparse_geometry
from mvslib.benchmark import digest, save_json
from mvslib.scene import UNIT_TO_METRES, load_scene, read_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unit", choices=UNIT_TO_METRES, required=True)
    parser.add_argument("--depth-bounds", type=float, nargs=2, required=True,
                        metavar=("NEAR", "FAR"), help="Positive scene-wide camera-Z bounds in scene units")
    parser.add_argument("--sparse-manifest", type=Path, help="Bind external sparse XYZ as workspace provenance")
    parser.add_argument("--sources", type=int, help="Limit each reference to this many ordered sources")
    args = parser.parse_args()
    scene, out = args.scene.resolve(), args.out.resolve()
    near, far = args.depth_bounds
    if out.exists() or out.is_relative_to(scene):
        parser.error("Choose a fresh workspace outside the input scene")
    if not np.isfinite([near,far]).all() or not 0 < near < far:
        parser.error("Require finite and increasing positive depth bounds")
    if args.sources is not None and args.sources < 1:
        parser.error("Source count must be positive")
    geometry = inspect_sparse_geometry(scene,args.sparse_manifest,unit=args.unit) if args.sparse_manifest else None
    pairs = read_pairs(scene/"pair.txt")
    if args.sources is not None:
        if any(len(sources) < args.sources for sources in pairs.values()):
            parser.error("A reference has fewer nominated sources than requested")
        pairs = {ref: sources[:args.sources] for ref, sources in pairs.items()}
    views, _ = load_scene(scene)
    names, cameras, poses, source_assets = {}, [], [], {}
    for i,(physical,view) in enumerate(sorted(views.items()),1):
        image = next(path for path in (scene/"images").glob(f"{physical:08d}.*")
                     if path.suffix in {".png",".jpg",".jpeg"})
        names[physical] = image.name
        source_assets[image.name] = digest(image)
        h,w = view.rgb.shape[:2]
        k,t = view.K,view.T
        if not np.allclose(k[0,1],0) or not np.allclose(k[1,0],0):
            raise ValueError("COLMAP PINHOLE requires zero camera skew")
        cameras.append(f"{i} PINHOLE {w} {h} {k[0,0]} {k[1,1]} {k[0,2]} {k[1,2]}")
        x,y,z,wq = Rotation.from_matrix(t[:3,:3]).as_quat()
        poses.extend([f"{i} {wq} {x} {y} {z} {t[0,3]} {t[1,3]} {t[2,3]} {i} {image.name}",""])
    if any(not sources for sources in pairs.values()):
        raise ValueError("Each reference needs a nominated source")
    out.mkdir(parents=True,exist_ok=False)
    for folder in ("images","sparse","stereo"):
        (out/folder).mkdir()
    for name,sha in source_assets.items():
        dst = out/"images"/name
        shutil.copyfile(scene/"images"/name,dst)
        if digest(dst) != sha:
            raise ValueError("Input image changed during workspace preparation")
    (out/"sparse/cameras.txt").write_text("\n".join(cameras)+"\n")
    (out/"sparse/images.txt").write_text("\n".join(poses)+"\n")
    (out/"sparse/points3D.txt").write_text("# Fixed-pose workspace without sparse triangulated points\n")
    (out/"stereo/patch-match.cfg").write_text("".join(
        names[ref]+"\n"+", ".join(names[source] for source in srcs)+"\n"
        for ref,srcs in pairs.items()
    ))
    (out/"stereo/fusion.cfg").write_text("".join(names[ref]+"\n" for ref in pairs))
    calibration = dict(unit=args.unit,depth_bounds=list(args.depth_bounds),
              pair_sha256=digest(scene/"pair.txt"),camera_sha256={
                  str(i):digest(scene/"cams"/f"{i:08d}_cam.txt") for i in views},images=source_assets,
              physical_image_names=names)
    if args.sources is not None:
        calibration["ordered_sources"] = pairs
    if geometry is not None:
        calibration["external_sparse_geometry"] = geometry
    save_json(out/"fixed_calibration.json",calibration)


if __name__ == "__main__":
    main()
