# Algorithm platform quickstart

Run from this development checkout with optional PyTorch dependencies. See
the [stable release](RELEASE_V02.md) for v0.2.0 commands. The [source-resolved matching atlas](SOURCE_MECHANISMS.md) documents what each regularizer sees.

```bash
mvslib list-models
mvslib list-models --all
mvslib demo runs/demo --seed 17
for model in mvsnet casmvsnet; do
  mvslib train --model "$model" --config "configs/experiments/${model}_fixture.yaml" \
    --scene runs/demo --out "runs/train-$model"
done
mvslib predict --model mvsnet --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/demo --checkpoint runs/train-mvsnet/model.ckpt --out runs/prediction
mvslib reconstruct --model casmvsnet --config configs/experiments/casmvsnet_fixture.yaml \
  --scene runs/demo --checkpoint runs/train-casmvsnet/model.ckpt --out runs/reconstruction
mvslib benchmark --models mvsnet casmvsnet --dataset calibrated --scene runs/demo \
  --configs mvsnet=configs/experiments/mvsnet_fixture.yaml casmvsnet=configs/experiments/casmvsnet_fixture.yaml \
  --checkpoints mvsnet=runs/train-mvsnet/model.ckpt casmvsnet=runs/train-casmvsnet/model.ckpt \
  --reference runs/demo/reference.npy --out runs/native-benchmark --profile-flops
```

The model ID must agree with the resolved YAML. Common reconstruction uses the
same data and fusion settings. The optional FLOP profile counts supported
operators on the first reference in a separate forward. Retain its method
and input shape when comparing values.

## Author and classical runtimes

Use an explicitly nominated author environment, external checkout and
checkpoint. The adapters retain the pinned author graph. Common fusion and
author filtering remain separate experiment choices.

The [support matrix](MODEL_SUPPORT.md) distinguishes an upstream link, a
launch adapter, a verified prediction, and a scored reconstruction. Use
`mvslib list-models --all` to include source-only entries. Check the route
and the linked receipt before choosing a method for a real benchmark.

```bash
mvslib reconstruct --model patchmatchnet --adapter-root "$MVSLIB_CHECKOUT" \
  --runtime-python "$AUTHOR_PYTHON" --repo "$PATCHMATCH_CHECKOUT" \
  --checkpoint "$WEIGHTS" --sha256 "$SHA256" --scene "$DTU_PREPARED" \
  --out runs/patchmatch-common --device cpu --sources 4 --interval-scale 1.06
```

Other author routes include GeoMVSNet, UCS-Net author weights, MVSFormer++
and CasMVSNet author FPN. The original MVSNet TensorFlow route exports native
PFM and intrinsics. Preserve that grid in its
[conversion and evaluation](V04_VERIFICATION.md).

### Inspect source-wise matching

Native cascaded configurations support `model_options.retain_evidence: true`.
Each `StagePrediction` then retains features `[B,V,C,h,w]`, source
evidence `[B,V-1,C_or_G,D,h,w]`, and pre-regularization cost
`[B,C_or_G,D,h,w]`. The `view_support` mask follows the original source
order, and `proposal_valid` marks the candidate slots before matching.
Retaining these tensors increases memory. Limit captures to the selected
references and retain their physical source IDs and camera transforms.

The native masked variance and weighted groupwise reducers expose
different contracts from the pinned author graphs. For example, the
CasMVSNet compatibility graph accumulates first and second moments across
all input views. Archived `z_mm` and `confidence` exports support
reprojection and fusion replay; use a separately verified capture when
you need source-wise evidence or the candidate posterior.

GoMVS needs one zero-padded physical-reference NPY per view passed via
`--normals`. Real checkpoints also require a digest and a deployment provenance
manifest. Use the [external input guide](EXTERNAL_INPUTS.md) for the exact
format and preflight command. Evidence for the public adapter includes an
untrained synthetic CPU forward.

COLMAP takes an existing undistorted workspace with images, a calibrated
sparse model and the two dense configuration files. Review the plan first.

```bash
mvslib reconstruct --model colmap --adapter-root "$MVSLIB_CHECKOUT" \
  --scene "$COLMAP_DENSE_WORKSPACE" --out runs/colmap --colmap /path/to/colmap
```

Use `--check-runtime` to verify the CUDA build before planning PatchMatch.
The route hashes these inputs before planning PatchMatch and geometric
fusion. Add `--execute` only in an authorized environment. Execution stages
a fresh workspace. A real dense run and scale registration remain open.

An isolated CUDA PyCOLMAP wheel is also supported. The scan17 CPU preflight
imported COLMAP's Linux x86-64 CPython 3.10 CUDA 12 wheel at version 3.13.0
and read back all 49 calibrated cameras and their four ordered sources.
This preflight confirms the compiled backend and the fixed-pose inputs.

```bash
python tools/prepare_colmap_fixed.py --scene "$CALIBRATED_SCENE" \
  --out runs/scan17-fixed --unit mm --depth-bounds 425 931.15 --sources 4
mvslib reconstruct --model colmap --adapter-root "$MVSLIB_CHECKOUT" \
  --runtime-python "$PYCOLMAP_PYTHON" --backend pycolmap --check-runtime \
  --scene runs/scan17-fixed --out runs/scan17-dense
```

The bounds in this example belong to the calibrated scan17 workspace.
Use your own camera-Z bounds in the selected workspace units. The fixed
camera builder uses explicit source lists and depth bounds with an empty
sparse track file. Attach sparse tracks triangulated from RGB with fixed
calibration before using `--execute` for native multiview fusion. The empty
model can be used for PatchMatch with explicit bounds and sources, but native
fusion needs shared tracks to form overlapping views. See the
[scan17 split-protocol results](ENGINEERING_BENCHMARKS.md). [Official CUDA wheel](https://pypi.org/project/pycolmap-cuda12/3.13.0/#files)

## Sealed scoring

Use `mvslib benchmark --models arm_a arm_b --manifest manifest.json --out runs/score`
for native, external or mixed output artifacts. The models select the exact
set of arms. See [manifest semantics](RESEARCH_FRAMEWORK.md#benchmark-tracks).
JSON manifests work with the base install. The optional `.[yaml]` extra adds YAML manifests.
Each scored comparison emits JSON, CSV, Markdown and LaTeX. Official external
receipts retain their original structured score. Missing measurement fields
are blank. An optional hashed arm resources descriptor supplies a JSON
receipt with the cloud SHA-256 and measurement fields parameters,
counted_flops, peak_cuda_allocated_bytes, inference_s, fusion_s, and
scene_wall_s. Include reference_count to report mean_reference_inference_s. FLOPs require a profile method and reference ID. A separate depth_metrics
descriptor can attach a hashed receipt with cloud_sha256,
depth_reference_sha256, depth_mae_mm and label_coverage. Use the calibrated
depth evaluator for that receipt and hash its exact aligned labels.

## Add an algorithm

1. Native networks consume MVSBatch and return Prediction. Register the
   model factory or reuse the composable native stages. Use the
   [external integration example](RESEARCH_INTEGRATION.md) for candidate
   axes, calibration and independent evidence.
2. External routes use separate author environments. Pin graph, preprocessing,
   checkpoint and evaluation assets. Standardize calibrated outputs before
   using common fusion.
3. Update [the algorithm directory](../mvslib/algorithms.json) with the
   source, license, runtime, capability and evidence. Rebuild the public
   tables using the commands in [CONTRIBUTING](../CONTRIBUTING.md).
4. Use the [2×2 fixture](../configs/ablations/axis_readout_fixture.yaml) for
   equal-input and equal-budget tests. See the [dataset matrix](DATASET_MATRIX.md)
   for scene intake and the [component tutorial](COMPONENT_TUTORIAL.md) for
   module replacement.

The public [custom model example](../examples/custom_native_model.py) uses a
native factory with a distinct ID and inherits the fixture configuration.
Run it from the source checkout with the example module on the import path.

```bash
PYTHONPATH=. mvslib train --model tutorial_inverse_mvs --plugin examples.custom_native_model \
  --config configs/experiments/custom_model_fixture.yaml \
  --scene runs/demo --out runs/custom-model
```

For per-reference depth and confidence PNGs use tools/visualize.py.
For two or more aligned PLY or NPY clouds, tools/render_cloud_comparison.py
projects nearest-reference distance into one nominated camera with a shared
display cap. Match the camera and all point clouds to the declared frame and
unit. The red tail is a severe nearest-surface diagnostic.
