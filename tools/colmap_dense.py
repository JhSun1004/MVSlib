"""Use a caller-supplied undistorted COLMAP workspace for dense MVS."""

import argparse
import importlib
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import struct
from time import perf_counter

from mvslib.benchmark import digest, read_cloud, save_json


def verify_cuda_colmap(executable):
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError("COLMAP executable not found")
    info = subprocess.check_output([binary,"-h"],text=True,stderr=subprocess.STDOUT,timeout=30)
    banner = info.splitlines()[:8]
    if not any(re.search(r"\bwith CUDA\b", line, re.IGNORECASE) for line in banner):
        raise ValueError("COLMAP banner does not confirm a CUDA-enabled PatchMatch build")
    subprocess.run([binary,"patch_match_stereo","-h"],stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE,check=True,timeout=30)
    return dict(binary_sha256=digest(binary), version=banner)


def verify_cuda_pycolmap():
    try:
        module = importlib.import_module("pycolmap")
        core = importlib.import_module("pycolmap._core")
    except ImportError as error:
        raise RuntimeError("Install the CUDA PyCOLMAP wheel in the selected runtime") from error
    if not (getattr(module, "has_cuda", False) and hasattr(module, "patch_match_stereo")
            and hasattr(module, "stereo_fusion") and hasattr(module, "PatchMatchOptions")):
        raise ValueError("PyCOLMAP runtime lacks CUDA PatchMatch or Stereo Fusion")
    return module, dict(version=module.__version__, has_cuda=True,
                        extension_sha256=digest(core.__file__))


def run_pycolmap(module, workspace, cloud, bounds):
    patch = module.PatchMatchOptions()
    patch.geom_consistency = True
    if bounds is not None:
        patch.depth_min, patch.depth_max = bounds
    start = perf_counter()
    module.patch_match_stereo(str(workspace), options=patch)
    middle = perf_counter()
    module.stereo_fusion(str(cloud), str(workspace), input_type="geometric")
    return middle - start, perf_counter() - middle


def has_sparse_points(path):
    if path.suffix == ".bin":
        with path.open("rb") as stream:
            header = stream.read(8)
        return len(header) == 8 and struct.unpack("<Q", header)[0] > 0
    with path.open(encoding="utf-8") as stream:
        return any(line.strip() and not line.lstrip().startswith("#") for line in stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--backend", choices=("cli", "pycolmap"), default="cli",
                        help="Use the native executable or the CUDA Python wheel")
    parser.add_argument("--check-runtime", action="store_true", help="Validate CUDA build and PatchMatch command")
    parser.add_argument("--execute", action="store_true", help="Run the external dense backend using authorized resources")
    args = parser.parse_args()
    scene, out = args.scene.resolve(), args.out.resolve()
    if out.exists() or out.is_relative_to(scene):
        parser.error("Use a fresh output outside the input workspace")
    sparse = ("cameras", "images", "points3D")
    suffix = next((ext for ext in ("bin","txt")
                   if all((scene/"sparse"/f"{name}.{ext}").is_file() for name in sparse)), None)
    images = sorted(p for p in (scene/"images").rglob("*") if p.is_file())
    configs = [scene/"stereo"/name for name in ("patch-match.cfg","fusion.cfg")]
    if not suffix or not images or not all(p.is_file() for p in configs):
        parser.error("Need undistorted images, calibrated sparse model and the two dense configuration files")
    assets = [*images,*configs,*(scene/"sparse"/f"{name}.{suffix}" for name in sparse)]
    inputs = {p.relative_to(scene).as_posix():digest(p) for p in assets}
    workspace = out/"workspace"
    patch = [args.colmap,"patch_match_stereo","--workspace_path",str(workspace),
             "--workspace_format","COLMAP","--PatchMatchStereo.geom_consistency","true"]
    fixed = scene/"fixed_calibration.json"
    bounds = None
    if fixed.is_file():
        calibration = json.loads(fixed.read_text())
        near, far = calibration["depth_bounds"]
        if not (math.isfinite(near) and math.isfinite(far) and 0 < near < far):
            parser.error("Fixed-calibration workspace requires finite positive depth bounds")
        bounds = near, far
        inputs[fixed.name] = digest(fixed)
        assets.append(fixed)
        patch.extend(["--PatchMatchStereo.depth_min",str(near),"--PatchMatchStereo.depth_max",str(far)])
    fuse = [args.colmap,"stereo_fusion","--workspace_path",str(workspace),"--workspace_format","COLMAP",
            "--input_type","geometric","--output_path",str(out/"cloud.ply")]
    native_fusion_ready = has_sparse_points(scene / "sparse" / f"points3D.{suffix}")
    if args.execute and not native_fusion_ready:
        parser.error("Native multiview fusion requires sparse tracks. Triangulate RGB matches with the supplied camera poses before executing this combined route.")
    report = dict(protocol="colmap_author_geometric",inputs=inputs,backend=args.backend,mode="plan",
                  sparse_points_present=native_fusion_ready)
    if args.backend == "cli":
        report["commands"] = [patch,fuse]
    else:
        report["operations"] = ["pycolmap.patch_match_stereo", "pycolmap.stereo_fusion"]
    if fixed.is_file():
        report["fixed_calibration"] = calibration
    if args.check_runtime or args.execute:
        if args.backend == "cli":
            report["runtime"] = verify_cuda_colmap(args.colmap)
        else:
            module, report["runtime"] = verify_cuda_pycolmap()
    if args.execute:
        wall_start = perf_counter()
        out.mkdir(parents=True,exist_ok=False)
        for entry in assets:
            target = workspace/entry.relative_to(scene)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(entry,target)
            if digest(target) != inputs[entry.relative_to(scene).as_posix()]:
                raise ValueError("COLMAP workspace input changed during staging")
        cloud = out/"cloud.ply"
        if args.backend == "cli":
            with (out/"colmap.log").open("x") as log:
                start = perf_counter()
                subprocess.run(patch,stdout=log,stderr=subprocess.STDOUT,check=True)
                middle = perf_counter()
                subprocess.run(fuse,stdout=log,stderr=subprocess.STDOUT,check=True)
            patch_s, fusion_s = middle-start, perf_counter()-middle
            version = report["runtime"]["version"][:5]
        else:
            patch_s, fusion_s = run_pycolmap(module, workspace, cloud, bounds)
            version = report["runtime"]["version"]
        points = len(read_cloud(cloud))
        if not points:
            raise ValueError("COLMAP produced an empty reconstruction")
        report.update(mode="external_reconstruction",version=version,
                      patch_match_s=patch_s,fusion_s=fusion_s,points=points,
                      cloud_sha256=digest(cloud),scene_wall_s=perf_counter()-wall_start)
        save_json(out/"run.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
