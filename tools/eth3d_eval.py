"""Collect local official ETH3D multi-view scores in metres."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
from time import perf_counter
from xml.etree import ElementTree

from mvslib.benchmark import digest, save_json


TOLERANCES = (.01, .02, .05, .1, .2, .5)
EVALUATOR_UPSTREAM = "0daa4f4de036d47d37a6ba054c51fd66642ef896"


def score_rows(output):
    fields = {"Tolerances": "threshold_m", "Completenesses": "recall",
              "Accuracies": "precision", "F1-scores": "f"}
    parsed = {}
    for line in output.splitlines():
        key, _, values = line.partition(":")
        if key in fields:
            parsed[fields[key]] = [float(value) for value in values.split()]
    if (set(parsed) != set(fields.values()) or parsed["threshold_m"] != list(TOLERANCES)
            or any(len(values) != len(TOLERANCES) for values in parsed.values())):
        raise ValueError("Expected the six standard ETH3D tolerance results")
    if any(not math.isfinite(x) or not 0 <= x <= 1
           for key in ("precision", "recall", "f") for x in parsed[key]):
        raise ValueError("Expected finite ETH3D score fractions")
    return [dict(zip(parsed, values)) for values in zip(*parsed.values())]


def reference_scans(mlp):
    root = mlp.parent.resolve()
    manifest = {}
    for mesh in ElementTree.parse(mlp).findall(".//MLMesh"):
        path = (root / mesh.attrib["filename"]).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".ply":
            raise ValueError("ETH3D references must be local PLY files in the scan directory")
        manifest[path.relative_to(root).as_posix()] = digest(path)
    if not manifest:
        raise ValueError("The ETH3D MLP contains no scans")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("evaluator", "cloud", "mlp", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--evaluator-sha256", required=True)
    args = parser.parse_args()
    binary = args.evaluator.resolve()
    actual = digest(binary)
    if actual != args.evaluator_sha256.lower():
        raise ValueError("Evaluator binary digest differs")
    identity = dict(cloud_sha256=digest(args.cloud), mlp_sha256=digest(args.mlp),
                    reference_scans=reference_scans(args.mlp))
    args.out.mkdir(parents=True, exist_ok=False)
    command = [str(binary), "--reconstruction_ply_path", str(args.cloud.resolve()),
               "--ground_truth_mlp_path", str(args.mlp.resolve()),
               "--tolerances", ",".join(map(str,TOLERANCES))]
    start = perf_counter()
    with (args.out/"evaluation.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = perf_counter()-start
    rows = score_rows((args.out/"evaluation.log").read_text())
    save_json(args.out/"benchmark.json", dict(dataset="eth3d", protocol="eth3d_multiview_local",
              unit="m", evaluator_sha256=actual, upstream_build_reference=EVALUATOR_UPSTREAM,
              evaluation_s=elapsed, thresholds=rows, **identity))
    with (args.out/"benchmark.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["threshold_m","precision","recall","f"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
