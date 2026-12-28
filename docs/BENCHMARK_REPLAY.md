# Benchmark stage 2

## Reopening the first common cohort

The replay scored five existing DTU TRAIN scan2 point clouds against their
sealed laser, observation mask and ground plane. The four-source camera
manifest, physical references, fusion parameters and cloud digests matched
the historical receipts. This pass reads existing clouds and runs CPU scoring.

| Arm | Accuracy (mm) | Completeness (mm) | Overall (mm) |
|---|---:|---:|---:|
| CasMVSNet | 0.329889 | 0.216833 | 0.273361 |
| UCS-Net | 0.336662 | 0.216159 | 0.276410 |
| PatchmatchNet | 0.457787 | 0.240753 | 0.349270 |
| GeoMVSNet | 1.128400 | 0.295854 | 0.712127 |
| MVSFormer++ FlashAttention | 0.392501 | 0.227987 | 0.310244 |

All 120 compared scalar entries matched the historical exports exactly,
including accuracy, completeness, Overall, precision, recall and F at
the registered thresholds. Fixed-query gained, lost and net counts matched.
JSON, CSV, Markdown and LaTeX originate from the same replay. The fixed-camera
error comparison projects one visible predicted point per pixel and measures
distance to the same reference. Reference 11, camera geometry and depth
ordering are fixed across the five panels. Retain raw products at the site
that holds the authorized scene assets.

```bash
mvslib benchmark --models casmvsnet ucsnet_author patchmatchnet geomvsnet mvsformerpp \
  --manifest "$SEALED_DTU_TRAIN_MANIFEST" --out "$FRESH_SCORE_DIRECTORY"
```

The original MVSNet TensorFlow export retains its separate native depth and
intrinsics grid. See [verification scope](V04_VERIFICATION.md). Track A is
the [primary-source paper ledger](PAPER_BENCHMARKS.md). Author reproduction
and industrial limited-view evidence retain their B and D identities.

## GeoMVSNet parity gates

The pinned author DTU launcher uses five views and the released DTU
checkpoint. It consumes rectified light-3 images, normalizes RGB to [0,1],
caps width and height at 1600 and 1200 and floors resized dimensions to
multiples of 64. The loader divides the first two intrinsic rows of the
author camera format by four before resizing. Stage intrinsics scale again
for the 1/8, 1/4, 1/2 and full-resolution feature grids. The calibrated
common adapter takes K on its input RGB grid and applies only the stage
transforms. Feeding author-format K directly into the common adapter would
change geometry.

The author interval scale is 1.06 with a 192-depth base and evaluation
upper bound based on 191.5 intervals. The common scene derives its bounds
from its prepared camera fields; matching the interval-scale flag alone
does not guarantee identical endpoints. The default script selects Open3D
CUDA fusion with probability 0.3, distance 0.2 and four consistent votes.
The existing CPU author PCD result uses a separate author alternate. Common
scan2 uses 512×384 inputs, two votes, 1 px, 6 mm and confidence 0. Preserve
each protocol when comparing to the authors' DTU score. Cross-scene
prevalence requires another sealed pair of author and common runs.

- [Pinned preprocess and camera conventions](https://github.com/doubleZ0108/GeoMVSNet/blob/8ee8fd2cb06989f589e201cc9d15ad3189e4c563/datasets/dtu.py)
- [Pinned author DTU launcher](https://github.com/doubleZ0108/GeoMVSNet/blob/8ee8fd2cb06989f589e201cc9d15ad3189e4c563/scripts/dtu/test_dtu.sh)
- [Pinned author fusion recipes](https://github.com/doubleZ0108/GeoMVSNet/blob/8ee8fd2cb06989f589e201cc9d15ad3189e4c563/scripts/dtu/fusion_dtu.sh)

## Fixed-camera COLMAP preparation

```bash
python tools/prepare_colmap_fixed.py --scene "$RECTIFIED_SCENE" \
  --out "$FRESH_COLMAP_WORKSPACE" --unit mm --depth-bounds "$NEAR_MM" "$FAR_MM"
mvslib reconstruct --model colmap --adapter-root "$MVSLIB_CHECKOUT" \
  --scene "$FRESH_COLMAP_WORKSPACE" --out "$COLMAP_RUN" --colmap "$COLMAP_BINARY"
```

The prepared sparse text model keeps the input world-to-camera transforms,
explicit view ordering and original units. It uses a PINHOLE camera on the
already rectified RGB grid. With no triangulated tracks, explicit near/far
bounds are required. The launcher passes those bounds to PatchMatch and
records source manifests. The command shown is a plan. An authorized dense
backend run still has to verify fusion and evaluate the aligned cloud.
