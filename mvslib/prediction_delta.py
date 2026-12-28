"""Summarize paired camera-Z and confidence maps on an identical reference grid."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(left, right, confidence_limits=(.2,.5,.8,.9), depth_limits=(.5,1.,2.,4.,10.,50.)):
    files=sorted(p.name for p in left.glob("[0-9]*.npz"))
    if not files or files != sorted(p.name for p in right.glob("[0-9]*.npz")):
        raise ValueError("Runs must have the same nonempty reference list")
    if any((left/p).read_bytes() != (right/p).read_bytes() for p in ("inputs.json","config.json")):
        raise ValueError("Scene input or config manifests differ")
    errors=[]
    confidence_errors=[]
    confidence_flip={float(t):dict(enabled=0,disabled=0,tail_enabled=0,tail_disabled=0) for t in confidence_limits}
    ref_stats=[]
    for name in files:
        with np.load(left/name) as a, np.load(right/name) as b:
            d1,c1,d2,c2=(a["z_mm"],a["confidence"],b["z_mm"],b["confidence"])
        if len({x.shape for x in (d1,c1,d2,c2)})!=1 or d1.ndim!=2:
            raise ValueError(f"Incompatible camera grids for {name}")
        valid1=np.isfinite(d1)&(d1>0)&np.isfinite(c1)
        valid2=np.isfinite(d2)&(d2>0)&np.isfinite(c2)
        both=valid1&valid2
        delta=np.where(both,np.abs(d1-d2),0)
        conf=np.where(both,np.abs(c1-c2),0)
        errors.append(delta[both])
        confidence_errors.append(conf[both])
        tail=both&(delta>10)
        for threshold,counts in confidence_flip.items():
            kept1=valid1&(c1>=threshold)
            kept2=valid2&(c2>=threshold)
            enabled=kept2&~kept1
            disabled=kept1&~kept2
            for key,mask in (("enabled",enabled),("disabled",disabled),
                             ("tail_enabled",tail&enabled),("tail_disabled",tail&disabled)):
                counts[key]+=int(mask.sum())
        if both.any():
            worst=np.unravel_index(np.argmax(delta),delta.shape)
            ref_stats.append(dict(ref=int(Path(name).stem),shape=list(delta.shape),valid=int(both.sum()),
                                  only_left=int((valid1&~valid2).sum()),only_right=int((valid2&~valid1).sum()),
                                  max_mm=float(delta[worst]),worst_yx=list(map(int,worst)),
                                  worst_depth_mm=[float(d1[worst]),float(d2[worst])],
                                  worst_confidence=[float(c1[worst]),float(c2[worst])],
                                  over_10_mm=int(tail.sum())))
    def summary(values):
        values=np.concatenate(values)
        if not len(values):
            raise ValueError("No valid paired pixels")
        return dict(pixels=len(values),mean=float(values.mean(dtype=np.float64)),
                    p50=float(np.quantile(values,.50)),p95=float(np.quantile(values,.95)),
                    p99=float(np.quantile(values,.99)),p999=float(np.quantile(values,.999)),max=float(values.max()))
    merged=np.concatenate(errors)
    return dict(depth_mm=summary(errors),confidence=summary(confidence_errors),confidence_gates=confidence_flip,
                depth_exceedances={float(t):int((merged>t).sum()) for t in depth_limits},
                references=ref_stats)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left",type=Path)
    parser.add_argument("right",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    with args.out.open("x") as output:
        json.dump(compare(args.left,args.right),output,indent=2,allow_nan=False)
        output.write("\n")


if __name__=="__main__":
    main()
