"""Run an explicit DTU scene list with a pinned BridgeMVS or MonoMVSNet author checkout."""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image

from mvslib.benchmark import digest, read_cloud, save_json
from mvslib.scene import read_camera, read_pairs


RECIPES = {
    "bridgemvs_low": ("623a9840489c8ea997b90839423537d9754f0beb", "test_dtu.py", 1152, 832),
    "bridgemvs_high": ("623a9840489c8ea997b90839423537d9754f0beb", "test_dtu.py", 1600, 1152),
    "monomvsnet": ("04858189f0f69b9299750a7c5d2fd168c64086e7", "test_dtu_dypcd.py", 1152, 832),
}


def validate_inputs(root, scenes, *, raw_size=None):
    results = {}
    for name in scenes:
        folder = root / name
        pair_file = folder / "pair.txt"
        pairs = read_pairs(pair_file)
        refs = {}
        for ref, sources in pairs.items():
            if len(sources) < 4:
                raise ValueError(f"{name}/{ref} needs at least four ordered sources")
            filename = f"{ref:08d}.jpg"
            choices = [folder / sub / filename for sub in ("images_post", "images")]
            image = next((path for path in choices if path.is_file()), None)
            if image is None:
                raise FileNotFoundError(f"Missing JPG for {name}/{ref}")
            with Image.open(image) as pixels:
                size = list(pixels.size)
            if raw_size and any(dimension < limit for dimension, limit in zip(size, raw_size)):
                raise ValueError(f"{name}/{ref} needs original high-resolution imagery")
            camera = folder / "cams" / f"{ref:08d}_cam.txt"
            _, _, tail = read_camera(camera)
            if len(tail) < 2 or not all(math.isfinite(value) and value > 0 for value in map(float,tail[:2])):
                raise ValueError(f"{name}/{ref} has invalid DTU near or interval")
            refs[str(ref)] = dict(rgb_sha256=digest(image), camera_sha256=digest(camera),
                                  rgb_folder=image.parent.name, rgb_size=size, sources=sources[:4])
        results[name] = dict(pair_sha256=digest(pair_file), views=refs)
    return results


def check_runtime(repo, script):
    # The pinned author entry point imports its loader and extension modules before parsing --help.
    result = subprocess.run([sys.executable,"-B",str(repo / script),"--help"], cwd=repo,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    if result.returncode or "--testpath" not in result.stdout:
        raise RuntimeError(f"Author runtime import/help probe failed:\n{result.stdout[-4000:]}")
    return dict(python=sys.version.split()[0], author_help_passed=True)


def plan(args):
    revision, script, width, height = RECIPES[args.model]
    repo, scene, out = args.repo.resolve(), args.scene.resolve(), args.out.resolve()
    if out.exists() or out.is_relative_to(repo) or out.is_relative_to(scene):
        raise ValueError("Supply a fresh output directory outside the author checkout and data")
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if revision != actual or dirty.strip() or not (repo / script).is_file():
        raise ValueError("Expected a clean tracked author tree at the pinned revision")
    scenes = args.scene_list.read_text().splitlines()
    if (not scenes or len(scenes) != len(set(scenes))
            or not all(re.fullmatch(r"scan[1-9][0-9]*", name) and (scene / name).is_dir() for name in scenes)):
        raise ValueError("Supply a list of distinct, locally available DTU scan IDs")
    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = digest(checkpoint)
    if checkpoint_sha != args.sha256.lower():
        raise ValueError("Checkpoint digest differs from the nominated asset")
    recorded_scenes = out / "scenes.txt"
    command = [sys.executable, "-B", str(repo / script), "--testpath", str(scene),
               "--testlist", str(recorded_scenes), "--loadckpt", str(checkpoint),
               "--outdir", str(out / "author"), "--batch_size", "1", "--num_view", "5",
               "--interval_scale", "1.06", "--conf", "0.55", "--max_h", str(height), "--max_w", str(width)]
    if args.model.startswith("bridgemvs"):
        command.extend(["--ndepths", "32,16,8,4", "--depth_inter_r", "2.0,1.0,1.0,0.5",
                        "--no-metrics"])
        if args.model == "bridgemvs_high":
            command.append("--use_raw_train")
        if args.mono_weights:
            command.extend(["--mono-weights", str(args.mono_weights.resolve())])
    else:
        if args.mono_weights:
            raise ValueError("MonoMVSNet resolves its two priors in the author checkout")
        command.extend(["--dataset", "general_eval_vit", "--ndepths", "8,8,4,4", "--attn_temp", "2"])
    priors = {}
    if args.model == "monomvsnet":
        for name in ("depth_anything_v2_vits.pth", "TEED_model.pth"):
            priors[name] = digest(repo / "pre_trained_weights" / name)
    else:
        prior = args.mono_weights or repo / "pre_trained_weights/depth_anything_v2_vitb.pth"
        priors[prior.name] = digest(prior)
    source = validate_inputs(scene,scenes,raw_size=(width,height) if args.model=="bridgemvs_high" else None)
    return dict(mode="plan", track="author", protocol=args.model+"_author_dtu",
                revision=revision, checkpoint_sha256=checkpoint_sha, prior_sha256=priors,
                scene_list_sha256=digest(args.scene_list), scenes=scenes, image_size=[width,height],
                inputs=source, command=command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RECIPES, required=True)
    for field in ("repo", "scene", "out", "scene-list", "checkpoint"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Expected author checkpoint SHA-256")
    parser.add_argument("--mono-weights", type=Path, help="Optional BridgeMVS mono checkpoint")
    parser.add_argument("--check-runtime", action="store_true", help="Import pinned author CLI without inference")
    parser.add_argument("--execute", action="store_true", help="Use the current authorized GPU runtime")
    args = parser.parse_args(argv)
    report = plan(args)
    if args.check_runtime or args.execute:
        report["runtime"] = check_runtime(args.repo.resolve(),RECIPES[args.model][1])
    if args.execute:
        args.out.mkdir(parents=True)
        (args.out / "scenes.txt").write_text("\n".join(report["scenes"])+"\n")
        start = perf_counter()
        with (args.out / "author.log").open("x") as log:
            subprocess.run(report["command"], cwd=args.repo, stdout=log, stderr=subprocess.STDOUT, check=True)
        report["scene_wall_s"] = perf_counter()-start
        report["reconstructions"] = {}
        for scene in report["scenes"]:
            cloud = args.out / "author" / f"mvsnet{int(scene[4:]):03d}_l3.ply"
            points = len(read_cloud(cloud))
            if not points:
                raise ValueError(f"Empty author reconstruction for {scene}")
            report["reconstructions"][scene] = dict(points=points, cloud_sha256=digest(cloud))
        report["mode"] = "external_reconstruction"
        save_json(args.out / "run.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
