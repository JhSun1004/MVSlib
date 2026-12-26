"""Compare two MVSFormer++ scene runs on fixed cameras, views and checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np

from mvslib.benchmark import save_json


def read_json(path):
    return json.loads(path.read_text())


def delta(first, second):
    if first.shape != second.shape or not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Paired arrays must have identical shapes and finite values")
    error = np.abs(first.astype(np.float32) - second.astype(np.float32))
    p95, p99 = np.quantile(error, [.95, .99])
    return dict(shape=list(error.shape),mean=float(error.mean(dtype=np.float64)),
                p95=float(p95),p99=float(p99),maximum=float(error.max()),
                equal_fraction=float(np.count_nonzero(error == 0)/error.size))


def compare(first, second, *, allow_subset=False):
    a, b = (read_json(p/"run.json") for p in (first,second))
    for name in ("checkpoint_sha256","revision","model","torch_version","device"):
        if a[name] != b[name]:
            raise ValueError(f"Mismatched {name}")
    if any(read_json(first/file) != read_json(second/file) for file in ("inputs.json","config.json")):
        raise ValueError("Input identity or scene config differs")
    right_refs = {v["ref"] for v in b["views"]}
    left = [v for v in a["views"] if not allow_subset or v["ref"] in right_refs]
    if [(v["ref"],v["sources"]) for v in left] != [(v["ref"],v["sources"]) for v in b["views"]]:
        raise ValueError("Physical views or source order differ")
    stages, outputs = {}, {}
    for row in left:
        ref = row["ref"]
        stem = f"{ref:08d}.npz"
        with np.load(first/stem) as x, np.load(second/stem) as y:
            outputs[ref] = {k:delta(x[k],y[k]) for k in ("z_mm","confidence")}
        left, right = (p/f"stage-arrays-{stem}" for p in (first,second))
        if left.exists() != right.exists():
            raise ValueError(f"Missing paired trace for {ref}")
        if left.exists():
            trace = f"trace-{ref:08d}.json"
            ra, rb = (read_json(p/trace) for p in (first,second))
            if ra["rgb"] != rb["rgb"] or [s["fields"]["projection"] for s in ra["stages"]] != [
                s["fields"]["projection"] for s in rb["stages"]
            ]:
                raise ValueError(f"Normalized RGB or calibrated projections differ for {ref}")
            with np.load(left) as x, np.load(right) as y:
                if set(x.files) != set(y.files) or len(x.files) != 28:
                    raise ValueError(f"Expected all seven fields across four stages for {ref}")
                stages[ref] = {k:delta(x[k],y[k]) for k in x.files}
    if not stages:
        raise ValueError("No paired stage traces")
    return dict(stages=stages,outputs=outputs,arms=[
        dict(backend=r["model_spec"]["attention_backend"],bf16=r["bf16"],precision=r["precision"],
             sdpa_enabled=r["sdpa_enabled"],inference_s=r["inference_s"],
             parameters=r["parameters"],peak_cuda_allocated_bytes=r["peak_cuda_allocated_bytes"])
        for r in (a,b)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--allow-subset",action="store_true",help="Allow the second arm to use an ordered subset")
    args = parser.parse_args()
    save_json(args.out,compare(args.first,args.second,allow_subset=args.allow_subset))


if __name__ == "__main__":
    main()
