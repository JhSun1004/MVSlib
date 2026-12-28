"""Restore an original MVSNet TensorFlow checkpoint using the pinned author graph."""

import argparse
from pathlib import Path
import shutil
import subprocess

from mvslib.benchmark import digest, pfm, save_json
from mvslib.scene import read_pairs

MVSNET_REVISION = "3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True,help="Interpreter in the original author runtime")
    p.add_argument("--scene",type=Path,required=True,help="Original JPG + camera + pair layout in mm")
    p.add_argument("--checkpoint-prefix",type=Path,required=True,help="TF checkpoint prefix without -STEP")
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--views",type=int,default=5)
    p.add_argument("--depths",type=int,default=192)
    p.add_argument("--max-height",type=int,default=864)
    p.add_argument("--max-width",type=int,default=1152)
    p.add_argument("--interval-scale",type=float,default=1.06)
    p.add_argument("--plan",action="store_true")
    args = p.parse_args()
    repo = args.repo.resolve()
    head = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head != MVSNET_REVISION:
        raise ValueError(f"Expected MVSNet author commit {MVSNET_REVISION}")
    subprocess.run(["git","-C",str(repo),"diff","--quiet","HEAD","--","cnn_wrapper","mvsnet"],check=True)
    stem = args.checkpoint_prefix.resolve()
    prefix = f"{stem.name}-{args.step}"
    shards = sorted(stem.parent.glob(prefix+".data-*-of-*"))
    index = stem.parent/(prefix+".index")
    if not index.is_file() or not shards:
        raise ValueError("Expected a TensorFlow index and data shards for the requested checkpoint step")
    if args.views < 2 or args.depths < 8 or args.depths % 8 or min(args.interval_scale,args.max_height,args.max_width) <= 0:
        raise ValueError("Invalid author inference view/image/depth settings")
    pairs = read_pairs(args.scene/"pair.txt")
    if min(map(len,pairs.values())) < args.views-1:
        raise ValueError("Each reference requires the specified number of distinct source views")
    output = args.out.resolve()
    argv = [
        str(args.python.resolve()),"test.py","--regularization","3DCNNs","--inverse_depth=false",
        "--refinement=false","--dense_folder",str(output),"--pretrained_model_ckpt_path",str(stem),
        "--ckpt_step",str(args.step),"--view_num",str(args.views),"--max_d",str(args.depths),
        "--max_h",str(args.max_height),"--max_w",str(args.max_width),
        "--interval_scale",str(args.interval_scale),
    ]
    files = [args.scene/"pair.txt"]
    for view in pairs:
        files.extend([args.scene/"images"/f"{view:08d}.jpg",args.scene/"cams"/f"{view:08d}_cam.txt"])
    manifest = {str(f.relative_to(args.scene)):digest(f) for f in files}
    record = dict(author_revision=head,checkpoint={f.name:digest(f) for f in (index,*shards)},argv=argv)
    if args.plan:
        import json
        print(json.dumps(record,indent=2))
        return
    output.mkdir(parents=True,exist_ok=False)
    for path in files:
        dst = output/path.relative_to(args.scene)
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,dst)
    save_json(output/"inputs.json",manifest)
    save_json(output/"author_inference.json",record)
    with (output/"author.log").open("w") as log:
        subprocess.run(argv,cwd=repo/"mvsnet",stdout=log,stderr=subprocess.STDOUT,check=True)
    for view in pairs:
        stem = output/"depths_mvsnet"/f"{view:08d}"
        d,m = pfm(stem.with_name(stem.name+"_init.pfm")),pfm(stem.with_name(stem.name+"_prob.pfm"))
        if d.shape != m.shape or not stem.with_suffix(".txt").is_file():
            raise ValueError(f"Incomplete author depth, confidence or calibrated camera for {view}")
    save_json(output/"run.json",dict(author_revision=head,views=len(pairs),state="author_prediction_verified"))


if __name__ == "__main__":
    main()
