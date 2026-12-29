"""Use a caller-supplied undistorted COLMAP workspace for dense MVS."""

import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--colmap", default="colmap")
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
    if fixed.is_file():
        calibration = json.loads(fixed.read_text())
        near, far = calibration["depth_bounds"]
        import math
        if not (math.isfinite(near) and math.isfinite(far) and 0 < near < far):
            parser.error("Fixed-calibration workspace requires finite positive depth bounds")
        inputs[fixed.name] = digest(fixed)
        assets.append(fixed)
        patch.extend(["--PatchMatchStereo.depth_min",str(near),"--PatchMatchStereo.depth_max",str(far)])
    fuse = [args.colmap,"stereo_fusion","--workspace_path",str(workspace),"--workspace_format","COLMAP",
            "--input_type","geometric","--output_path",str(out/"cloud.ply")]
    report = dict(protocol="colmap_author_geometric",inputs=inputs,commands=[patch,fuse],mode="plan")
    if fixed.is_file():
        report["fixed_calibration"] = calibration
    if args.check_runtime or args.execute:
        report["runtime"] = verify_cuda_colmap(args.colmap)
    if args.execute:
        wall_start = perf_counter()
        out.mkdir(parents=True,exist_ok=False)
        for entry in assets:
            target = workspace/entry.relative_to(scene)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(entry,target)
            if digest(target) != inputs[entry.relative_to(scene).as_posix()]:
                raise ValueError("COLMAP workspace input changed during staging")
        start = perf_counter()
        with (out/"colmap.log").open("x") as log:
            subprocess.run(patch,stdout=log,stderr=subprocess.STDOUT,check=True)
            middle = perf_counter()
            subprocess.run(fuse,stdout=log,stderr=subprocess.STDOUT,check=True)
        cloud = out/"cloud.ply"
        fusion_s = perf_counter()-middle
        points = len(read_cloud(cloud))
        if not points:
            raise ValueError("COLMAP produced an empty reconstruction")
        report.update(mode="external_reconstruction",version=report["runtime"]["version"][:5],
                      patch_match_s=middle-start,fusion_s=fusion_s,points=points,
                      cloud_sha256=digest(cloud),scene_wall_s=perf_counter()-wall_start)
        save_json(out/"run.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
