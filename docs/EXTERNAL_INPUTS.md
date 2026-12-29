# External geometry and model inputs

## Fixed cameras

Use rectified RGB, physical IDs in `pair.txt`, pixel-grid intrinsics and
world-to-camera transforms. Camera translations and depths share the scene
unit. The inspection command reads the calibrated inputs and records image
sizes, camera and RGB SHA-256, the pair digest and source order.

```bash
mvslib inspect-geometry runs/fixture --unit mm > camera-inputs.json
```

## World-space sparse geometry

External SfM or sensor priors can use a finite XYZ array stored as NPY or as
PLY vertices. Export the points in the calibrated scene world frame before
admission. The JSON below shows the schema. Use the `camera_inputs` object
from `mvslib inspect-geometry` and the SHA-256 of the point file.

```json
{
  "schema": 1,
  "frame": "scene_world",
  "unit": "mm",
  "role": "inference_prior",
  "cloud": {"path": "sparse.ply", "sha256": "<point-file-sha256>"},
  "camera_inputs": {"pair_sha256": "<pair-sha256>", "views": {}}
}
```

```bash
mvslib inspect-geometry runs/fixture --unit mm --sparse-manifest sparse.json
python tools/prepare_colmap_fixed.py --scene runs/fixture --out runs/fixed-colmap \
  --unit mm --depth-bounds 450 650 --sparse-manifest sparse.json
```

Inspection verifies the manifest against the actual inputs and reports
the positive visible camera-Z range in each view. The fixed-camera
workspace records the prior digest and coverage in `fixed_calibration.json`.
A tracked COLMAP sparse model with actual 2D observations may be supplied
as a complete external dense workspace. An XYZ-only cloud carries no track
correspondences. The fixed-camera exporter uses the nominated pair list
and declared depth bounds.

```bash
mvslib reconstruct --model colmap --adapter-root "$MVSLIB_CHECKOUT" \
  --scene runs/fixed-colmap --out runs/colmap-dense \
  --colmap "$CUDA_COLMAP_BINARY" --check-runtime
```

A successful runtime check identifies the executable and confirms its CUDA
build and PatchMatch command. Add `--execute` for an authorized dense run.
The command stages a fresh workspace with the calibrated inputs. See the
[COLMAP CLI](https://colmap.github.io/cli.html).

## GoMVS deployment normals

Supply a directory of NPY files named with the zero-padded physical
reference ID. The encoded array is `float32 [3,H,W]` in `[0,1]` for
camera-space XYZ. If the provider returns normals in world coordinates,
rotate the vectors into the corresponding camera and align them to the
actual input image before encoding. Generate these files with the named
deployment model on the exact inference inputs.

The manifest carries schema `1`, role `deployment_prediction`, encoding
`camera_xyz_chw_01`, a nonempty `producer`, its `weights_sha256`, the same
`camera_inputs` object and a `normals` dictionary mapping physical IDs
such as `"8"` to NPY SHA-256 values. This is a caller-provided provenance
claim supported by input and artifact identities.

```bash
mvslib predict --model gomvs --adapter-root "$MVSLIB_CHECKOUT" \
  --runtime-python "$GOMVS_PYTHON" --repo "$GOMVS_CHECKOUT" \
  --scene "$CALIBRATED_SCENE" --out runs/gomvs --sources 4 \
  --checkpoint "$GOMVS_WEIGHTS" --sha256 "$GOMVS_WEIGHTS_SHA256" \
  --normals "$NORMAL_DIRECTORY" --normal-manifest normals.json --preflight --check-runtime
```

The preflight runs in the nominated interpreter and validates the checkpoint,
view IDs, calibration and normal arrays before creating a model or allocating
GPU tensors. The runtime option also imports the author graph. Remove both
`--preflight` and `--check-runtime` to predict. The original GoMVS integration
uses RGB dimensions divisible by 32.

## Independent point-cloud evaluation

Score external reconstructions with an explicit aligned-world frame and
unit through the [Benchmark manifest](ALGORITHM_PLATFORM.md#sealed-scoring).
The built-in reader supports NPY XYZ and ASCII or binary XYZ PLY with
standard scalar properties. Keep the reference cloud in the evaluation
section of the manifest. For DTU, the laser, mask and plane belong to the
seeded evaluation section. For ETH3D, use the original scanner list and
official scores. Store inference priors and independent evaluation references
as distinct assets with their own identities.
