"""Prepare the scan2-compatible RGB and camera recipe from sealed DTU inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from mvslib.benchmark import digest, save_json
from mvslib.scene import read_camera, read_pairs


GRIDS = {512: 384, 768: 576, 1024: 768}


def grid_intrinsics(raw_k, width):
    """Transform calibration through the sealed 512 grid to the requested grid."""
    ratio = width / 512
    k = raw_k.copy()
    k[:2] *= 512 / 1600
    if width != 512:
        affine = np.array([[ratio, 0, (ratio - 1) / 2],
                           [0, ratio, (ratio - 1) / 2],
                           [0, 0, 1]])
        k = affine @ k
    return k


def prepare(rgb_root, source_cams, source_pairs, seal, out, width=512):
    import cv2

    size = (width, GRIDS[width])
    sources = {"rgb": rgb_root, "cams": source_cams}
    if seal["role"] not in {"train", "validation"}:
        raise ValueError("DTU common preparation requires an admitted TRAIN/DEV scene")
    if digest(source_pairs) != seal["pair_sha256"]:
        raise ValueError("DTU pair file does not match the intake receipt")
    pairs = read_pairs(source_pairs)
    if set(pairs) != set(range(49)) or min(map(len,pairs.values())) < 4:
        raise ValueError("The registered DTU recipe requires 49 references and four ordered sources")
    files = {"rgb": {i: sources["rgb"]/f"rect_{i+1:03d}_3_r5000.png" for i in pairs},
             "cams": {i: sources["cams"]/f"{i:08d}_cam.txt" for i in pairs}}
    for kind, assets in files.items():
        if set(seal[kind]) != {str(i) for i in pairs}:
            raise ValueError(f"Incomplete DTU {kind} intake seal")
        for i, path in assets.items():
            if digest(path) != seal[kind][str(i)]:
                raise ValueError(f"DTU {kind} source differs for view {i}")
    out.mkdir(parents=True,exist_ok=False)
    (out/"images").mkdir()
    (out/"cams").mkdir()
    (out/"pair.txt").write_bytes(source_pairs.read_bytes())
    fmt = lambda matrix: "\n".join(" ".join(format(x,".12g") for x in row) for row in matrix)
    cv2.setNumThreads(2)
    for i in pairs:
        rgb = cv2.imread(str(files["rgb"][i]),cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape != (1200,1600,3):
            raise ValueError(f"DTU light-3 raw input is not 1600×1200 at view {i}")
        k,t,tail = read_camera(files["cams"][i])
        if len(tail) not in (2,3,4):
            raise ValueError(f"DTU near/interval unset at view {i}")
        k = grid_intrinsics(k, width)
        image = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(out/"images"/f"{i:08d}.png"),image):
            raise OSError(f"Could not save DTU camera image {i}")
        (out/"cams"/f"{i:08d}_cam.txt").write_text(
            f"extrinsic\n{fmt(t)}\n\nintrinsic\n{fmt(k)}\n\n{' '.join(tail[:2])}\n",
            encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rgb-root","cams","pairs","seal","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--width", type=int, choices=GRIDS, default=512)
    a=p.parse_args()
    prepare(a.rgb_root,a.cams,a.pairs,json.loads(a.seal.read_text()),a.out,a.width)
    save_json(a.out/"preparation.json",dict(seal_sha256=digest(a.seal),rgb_size=[a.width,GRIDS[a.width]],
              ordered_sources=4,depth_count=192,interval_scale=1.06,
              files={str(path.relative_to(a.out)):digest(path) for path in sorted(a.out.rglob("*")) if path.is_file()}))


if __name__ == "__main__":
    main()
