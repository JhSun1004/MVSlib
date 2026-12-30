"""Compare sealed recurrent camera-Z states on one fixed reference raster."""

import argparse
import json
from pathlib import Path

import numpy as np

from mvslib.benchmark import digest
from mvslib.iteration_diagnostics import depth_update_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True, type=Path, help="Float NPY [initial + steps, H, W] in mm")
    parser.add_argument("--receipt", required=True, type=Path, help="Trace asset digest, grid identity and step telemetry")
    parser.add_argument("--labels", type=Path, help="Optional independent aligned label NPY in mm")
    parser.add_argument("--label-receipt", type=Path, help="Label asset digest and matching grid identity")
    parser.add_argument("--tolerance-mm", default=1., type=float)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    states_sha = digest(args.states)
    if receipt.get("states_sha256") != states_sha or not receipt.get("grid_sha256"):
        parser.error("Trace states and their physical image grid must match the sealed receipt")
    if (args.labels is None) != (args.label_receipt is None):
        parser.error("Labels require a separate identity receipt")
    depth = np.load(args.states, allow_pickle=False)
    rows = receipt["iterations"]
    if depth.ndim != 3 or not rows or len(depth) != len(rows) + 1:
        parser.error("Expect initial depth followed by one state per recorded update")
    labels = None
    label_sha = None
    if args.labels is not None:
        meta = json.loads(args.label_receipt.read_text())
        label_sha = digest(args.labels)
        if meta.get("labels_sha256") != label_sha or meta.get("grid_sha256") != receipt["grid_sha256"]:
            parser.error("Label asset and grid identity differ from the trace")
        labels = np.load(args.labels, allow_pickle=False)
    result = []
    for i, row in enumerate(rows, 1):
        if row.get("iteration") != i:
            parser.error("Iteration telemetry must be consecutive")
        metrics = depth_update_metrics(depth[i-1], depth[i], labels=labels, tolerance_mm=args.tolerance_mm)
        result.append(dict(telemetry=row, diagnostics=metrics))
    print(json.dumps(dict(trace_sha256=states_sha, grid_sha256=receipt["grid_sha256"],
                          labels_sha256=label_sha, scope="single_reference_diagnostic",
                          iterations=result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
