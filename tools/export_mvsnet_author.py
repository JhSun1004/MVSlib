"""Export original MVSNet predictions with the author's native calibrated grid."""

import argparse
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from mvslib.benchmark import pfm, save_json
from mvslib.neural.datasets import CalibratedScene


def export(run, out):
    info=json.loads((run/"author_inference.json").read_text())
    finished=json.loads((run/"run.json").read_text())
    refs=info["reference_ids"]
    pairs={int(k):v for k,v in info["source_ids"].items()}
    if (finished["state"]!="author_prediction_verified" or finished["views"]!=len(refs)
            or set(refs)!=set(pairs) or any(set(v)-set(refs) for v in pairs.values())):
        raise ValueError("Common fusion needs a completed author run with a closed reference graph")
    product=out/"scene"
    maps=out/"prediction"
    product.mkdir(parents=True,exist_ok=False)
    (product/"cams").mkdir()
    (product/"images").mkdir()
    maps.mkdir()
    rows=[str(len(refs))]
    prediction_rows=[]
    for ref in refs:
        filename=f"{ref:08d}"
        native=run/"depths_mvsnet"
        depth=pfm(native/(filename+"_init.pfm"))
        confidence=pfm(native/(filename+"_prob.pfm"))
        image=native/(filename+".jpg")
        with Image.open(image) as rgb:
            if (depth.shape!=confidence.shape or depth.shape!=rgb.size[::-1]
                    or not np.isfinite(depth).all() or not np.isfinite(confidence).all()):
                raise ValueError(f"Unaligned or invalid native output for {ref}")
        shutil.copyfile(image,product/"images"/image.name)
        shutil.copyfile(native/(filename+".txt"),product/"cams"/(filename+"_cam.txt"))
        sources=pairs[ref]
        rows.extend((str(ref)," ".join([str(len(sources)),*(f"{s} 1" for s in sources)])))
        np.savez_compressed(maps/(filename+".npz"),z_mm=depth,confidence=confidence)
        prediction_rows.append(dict(ref=ref,sources=sources,shape=list(depth.shape),
                                    confidence_max=float(confidence.max())))
    (product/"pair.txt").write_text("\n".join(rows)+"\n")
    cfg=dict(model="mvsnet_author",data=dict(unit="mm",sources=max(map(len,pairs.values()))))
    scene=CalibratedScene(product,**cfg["data"])
    save_json(maps/"config.json",cfg)
    save_json(maps/"inputs.json",scene.inputs)
    elapsed=[float(x) for x in re.findall(r"\(([\d.]+) sec/step\)",(run/"author.log").read_text())]
    report=dict(model="mvsnet_author",protocol="pinned_tensorflow_mvsnet_native_grid",
                revision=info["author_revision"],checkpoint=info["checkpoint"],runtime=info["runtime"],
                device="external",inference_s=sum(elapsed) if len(elapsed)==len(refs) else None,
                views=prediction_rows)
    save_json(maps/"run.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author_run",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    export(args.author_run,args.out)


if __name__=="__main__":
    main()
