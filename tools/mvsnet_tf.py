"""Restore an original MVSNet TensorFlow checkpoint using the pinned author graph."""

import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np

from mvslib.benchmark import digest, pfm, save_json
from mvslib.scene import read_pairs

MVSNET_REVISION = "3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True,help="Interpreter in the original author runtime")
    p.add_argument("--scene",type=Path,required=True,help="Calibrated JPG or PNG, cameras and pair layout in mm")
    p.add_argument("--checkpoint-prefix",type=Path,required=True,help="TF checkpoint prefix without -STEP")
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--views",type=int,default=5)
    p.add_argument("--depths",type=int,default=192)
    p.add_argument("--max-height",type=int,default=864)
    p.add_argument("--max-width",type=int,default=1152)
    p.add_argument("--interval-scale",type=float,default=1.06)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--compat-tf2",action="store_true",help="Use the pinned graph with a TF 2.15 compatibility interpreter")
    p.add_argument("--only-refs",nargs="+",type=int,help="Stage a diagnostic subset from a complete input graph")
    args = p.parse_args()
    repo = args.repo.resolve()
    head = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head != MVSNET_REVISION:
        raise ValueError(f"Expected MVSNet author commit {MVSNET_REVISION}")
    tracked=("cnn_wrapper","mvsnet","tools")
    subprocess.run(["git","-C",str(repo),"diff","--quiet","HEAD","--",*tracked],check=True)
    extras=subprocess.check_output(
        ["git","-C",str(repo),"ls-files","--others","--exclude-standard","--",*tracked],text=True,
    )
    if extras.strip():
        raise ValueError("Expected a clean author source tree")
    stem = args.checkpoint_prefix.resolve()
    prefix = f"{stem.name}-{args.step}"
    shards = sorted(stem.parent.glob(prefix+".data-*-of-*"))
    index = stem.parent/(prefix+".index")
    if not index.is_file() or not shards:
        raise ValueError("Expected a TensorFlow index and data shards for the requested checkpoint step")
    if args.views < 2 or args.depths < 8 or args.depths % 8 or min(args.interval_scale,args.max_height,args.max_width) <= 0:
        raise ValueError("Invalid author inference view/image/depth settings")
    pairs = read_pairs(args.scene/"pair.txt")
    refs = set(pairs) if args.only_refs is None else set(args.only_refs)
    if refs-set(pairs):
        raise ValueError("Selected references must exist in the scene graph")
    if min(len(pairs[ref]) for ref in refs) < args.views-1:
        raise ValueError("Each selected reference requires the specified number of distinct source views")
    selected = {ref:sources[:args.views-1] for ref,sources in pairs.items() if ref in refs}
    output = args.out.resolve()
    # The spelling of a virtualenv interpreter selects its pyvenv.cfg.
    script = [str(args.python.absolute()),"-B"]
    if args.compat_tf2:
        script.append(str(Path(__file__).with_name("mvsnet_tf_compat.py").resolve()))
    argv = [
        *script,"test.py","--regularization","3DCNNs","--inverse_depth=false",
        "--refinement=false","--dense_folder",str(output),"--pretrained_model_ckpt_path",str(stem),
        "--ckpt_step",str(args.step),"--view_num",str(args.views),"--max_d",str(args.depths),
        "--max_h",str(args.max_height),"--max_w",str(args.max_width),
        "--interval_scale",str(args.interval_scale),
    ]
    files = {Path("pair.txt"):args.scene/"pair.txt"}
    required = refs | {view for sources in selected.values() for view in sources}
    for view in sorted(required):
        image = Path("images")/f"{view:08d}.jpg"
        camera = Path("cams")/f"{view:08d}_cam.txt"
        source = args.scene/image
        if not source.is_file():
            source = source.with_suffix(".png")
        files.update({image:source,camera:args.scene/camera})
    manifest = {str(f.relative_to(args.scene)):digest(f) for f in files.values()}
    record = dict(author_revision=head,checkpoint={f.name:digest(f) for f in (index,*shards)},argv=argv,
                  reference_ids=list(selected),source_ids=selected,
                  runtime="tf2_v1_compat" if args.compat_tf2 else "external_tensorflow")
    if args.plan:
        import json
        print(json.dumps(record,indent=2))
        return
    output.mkdir(parents=True,exist_ok=False)
    for destination,source in files.items():
        dst = output/destination
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,dst)
    if args.only_refs is not None:
        pair_lines=[str(len(selected))]
        for ref,sources in selected.items():
            source_row=" ".join(f"{view} 1.0" for view in sources)
            pair_lines.extend((str(ref),f"{len(sources)} {source_row}"))
        (output/"pair.txt").write_text("\n".join(pair_lines)+"\n")
    record["staged_pair_sha256"]=digest(output/"pair.txt")
    save_json(output/"inputs.json",manifest)
    save_json(output/"author_inference.json",record)
    with (output/"author.log").open("w") as log:
        subprocess.run(argv,cwd=repo/"mvsnet",stdout=log,stderr=subprocess.STDOUT,check=True)
    for view in selected:
        stem = output/"depths_mvsnet"/f"{view:08d}"
        d,m = pfm(stem.with_name(stem.name+"_init.pfm")),pfm(stem.with_name(stem.name+"_prob.pfm"))
        if (d.shape != m.shape or not stem.with_suffix(".txt").is_file()
                or not (np.isfinite(d).all() and np.isfinite(m).all() and (d>0).any())):
            raise ValueError(f"Incomplete author depth, confidence or calibrated camera for {view}")
    save_json(output/"run.json",dict(author_revision=head,views=len(selected),runtime=record["runtime"],state="author_prediction_verified"))


if __name__ == "__main__":
    main()
