# Benchmark integration candidate

The development candidate extends the published v0.2.0 workflow. Use a fresh
Python 3.10+ environment and install from the candidate checkout. Use the
[development quickstart](ALGORITHM_PLATFORM.md) for the first synthetic
reconstruction. Use `pip install '.[yaml]'` for YAML scoring manifests,
`pip install '.[torch]'` for native training, and dedicated interpreters for
external author models.

## DTU common track

The [scalar results](results/dtu-common/README.md) cover five methods in five
scenes. The author, common, paper-reported and limited-view tracks each retain
their score semantics. In the seeded DTU implementation, lower Accuracy,
Completeness and Overall indicate shorter point-to-surface distances. In
ETH3D, the official Accuracy and Completeness are threshold scores. Higher
values are better.

Use the same reference, frame, unit and fusion policy for a paired benchmark.
Supply `reference_count` with `inference_s` to derive mean time per reference.
Attach measured `scene_wall_s` and profiled FLOPs when available. The
[resource contract](ALGORITHM_PLATFORM.md#sealed-scoring) includes profiling
details. Missing measurements remain blank.

## Replay an existing DTU reconstruction

Use the per-scene [sealed scoring manifest](BENCHMARK_REPLAY.md) to replay
the existing five arms. It binds the scored point clouds to the ordered
camera inputs, the fusion identity and the independent reference assets.
The published scalar tables provide a check on the resulting values. Each
operator supplies the original point clouds and DTU reference files locally.

```bash
mvslib benchmark --models casmvsnet ucsnet_author patchmatchnet geomvsnet mvsformerpp \
  --manifest "$SCENE_SCORING_MANIFEST" --out runs/scene-replay
python tools/aggregate_dtu_cohort.py "$COHORT_MANIFEST" --out runs/cohort-replay
```

The first command exports JSON, CSV, Markdown and LaTeX. The second checks
the selected five-scene cohort and computes its equal-weight macro. Keep
the 512×384 baseline and each resolution variant in separate receipts.
Use the same physical cameras and independent reference when comparing them.

## ETH3D cross-scene replay assets

[Courtyard and electro](results/eth3d-cross-scene/README.md) share a three-arm result table and document the electro validity revision. The CPU candidate geometry audit consumes the camera manifest and frozen CasMVSNet predictions. The DTU resolution tables retain their independent protocol.

## Author-native routes

Pass an explicit scene list of one available DTU scan per line. Prepare the
DTU layout expected by the nominated upstream checkout. The command checks
the tracked author revision, model digest and external prior files. Without
`--execute` it prints the plan. Use `--execute` in the author environment with
a reserved GPU. Add `--check-runtime` to run a bounded import probe in the
selected interpreter. The plan verifies the four ordered sources, camera
files, JPGs and prior digests. The high route also checks the original RGB
raster. Author reconstruction retains the native camera and filtering
implementation.

```bash
mvslib reconstruct --model bridgemvs_low --adapter-root "$MVSLIB_CHECKOUT" \
  --runtime-python "$AUTHOR_PYTHON" --repo "$BRIDGEMVS_CHECKOUT" \
  --scene "$AUTHOR_DTU_ROOT" --scene-list "$DTU_DEVELOPMENT_SCENES" \
  --checkpoint "$AUTHOR_CHECKPOINT" --sha256 "$AUTHOR_CHECKPOINT_SHA256" \
  --out runs/bridge-low --check-runtime
```

| Route | Author dimensions W×H | Recorded evidence |
|---|---|---|
| `bridgemvs_low` | 1152×832 | Historical real author-protocol reconstructions. New CLI launch plan. |
| `bridgemvs_high` | 1600×1152 | Published high checkpoint identity and large-image mode. New CLI launch plan. |
| `monomvsnet` | 1152×832 | Historical 196 real prediction artifacts. New CLI launch plan. |
| `gomvs` | dimensions divisible by 32 | Synthetic pinned forward. Real run requires author weights and deployment normals. |
| `colmap` | fixed or imported calibrated raster | Fixed-camera workspace fixture and dense CLI plan. Real PatchMatch requires a CUDA-enabled COLMAP build. |

BridgeMVS couples relative monocular depth with inverse-depth candidate updates
and bidirectional cost-volume fusion. MonoMVSNet uses relative-depth and TEED
edge priors for candidate generation and cross-view positional encoding.
GoMVS uses camera-aligned predicted normals for geometry-aware cost aggregation.
Match deployment normal hashes to RGB, K and T. Ground-truth normals belong only
in explicitly labeled oracle experiments. The
[method matrix](METHOD_MATRIX.md) records the source links and component roles.

The integration target is ten distinct reconstruction methods with real-scene
point-cloud evidence. Track author checkpoint loading, full scene prediction,
reconstruction, common score, training and resume as separate evidence.
The [support table](MODEL_SUPPORT.md) records the verified route levels.
TransMVSNet, GBi-Net, CasDiffMVS, MVSAnywhere and S2S-MVS remain in the source
and method index until their runtime contracts and outputs are verified.

### Evidence for a new route

| Stage | Evidence to retain |
|---|---|
| Source indexed | Paper, author revision, license, checkpoint entry and upstream configuration. |
| Adapter integrated | Confirmed input and output conventions, recorded checkpoint digest, reproducible command and isolated dependency requirements. |
| Real scene run | Dataset role, ordered physical views, camera and input digests, prediction or dense workspace receipt, and the fused cloud digest. Record device, peak memory, timed intervals and failures. |
| Independently scored | Frozen reference and evaluator, full metrics with units, and an explicit author or common protocol identity. |

For BridgeMVS high, preserve the native 1600×1152 grid, five input views
and matching high checkpoint. For MonoMVSNet, capture the separate
Depth Anything V2 and TEED dependencies of the author route. For GoMVS,
seal deployment normals against the actual input views. For COLMAP, use
the nominated intrinsics and poses with a CUDA PatchMatch build. These
routes retain separate evidence for historical runs and current scene
validation. Use the [three-grid benchmark](results/dtu-common/README.md)
as an example of a reproducible score and resource receipt.

## ETH3D and Tanks and Temples

Use the high-resolution multi-view scene's undistorted COLMAP calibration and
evaluation `scan_alignment.mlp` in metres. Camera adaptation must preserve
physical view IDs and transform intrinsics into the resized RGB grid.
`courtyard` is exposed public DEV. Preserve the existing research roles of
`pipes` and `delivery_area`. The central environment has the official scorer
and PCL 1.12. Bind that environment before a real evaluation.

### Courtyard minimal reproduction

Start with the ETH3D undistorted calibration converted to the MVSlib
camera layout, with metric near/far bounds and a frozen four-source pair
file. The courtyard development recipe contains 38 reference images.
Keep the original frame IDs and order throughout the pipeline. The
CasMVSNet adapter uses 768×512 RGB, scales the two image axes about pixel
centres and converts world-to-camera translation and depth bounds to mm.
`mvslib inspect-geometry "$COURTYARD_PREPARED" --unit mm` checks the result.

```bash
python tools/prepare_eth3d_cas.py prepare "$COURTYARD_CALIBRATED_METRES" runs/courtyard-input
python tools/author_scene.py --model casmvsnet --repo "$CAS_AUTHOR_REPO" \
  --checkpoint "$CAS_WEIGHTS" --sha256 "$CAS_WEIGHTS_SHA256" --scene runs/courtyard-input \
  --sources 4 --cas-kernels aten --out runs/courtyard-depth
python tools/fuse.py --config configs/experiments/eth3d_cas_common.yaml --scene runs/courtyard-input \
  --predictions runs/courtyard-depth --out runs/courtyard-fusion
python tools/prepare_eth3d_cas.py cloud-m runs/courtyard-fusion/cloud.ply runs/courtyard-metres.ply
```

Use a fusion configuration with `data.unit: mm`, four sources, 192 depth
candidates and interval scale 1.06. For the common arm, use two votes,
6 mm depth tolerance, a 1 px gate and zero minimum confidence. Keep the
common reconstruction and its ETH3D score separate from author-protocol
results, paper scores and industrial validation. Retain prediction and
fusion durations, allocated GPU peak and official evaluation wall time.

The [verified courtyard run](results/eth3d-courtyard/README.md) uses the
same ATen FP32 backend for all 38 references. To preflight a reference,
add `--only-refs 0` and nominate a separate output directory.

For a new independent site, build the [official ETH3D evaluator](https://github.com/ETH3D/multi-view-evaluation)
from revision `0daa4f4de036d47d37a6ba054c51fd66642ef896` in an isolated
prefix with Boost filesystem/system, Eigen and PCL. Then score a metre-space
cloud locally with the evaluation laser mesh list. The adapter records the raw
log, executable hash, evaluation hashes and six official threshold scores.
These are Accuracy, Completeness and F1 fractions at 1, 2, 5, 10, 20 and
50 cm. The ETH3D evaluation reference enters only after reconstruction.

```bash
python tools/eth3d_eval.py --evaluator "$ETH3D_BINARY" \
  --evaluator-sha256 "$ETH3D_BINARY_SHA256" --cloud "$RECONSTRUCTION_METRES" \
  --mlp "$COURTYARD_EVAL_MLP" --out runs/courtyard-score
```

For Tanks and Temples, use the dataset's alignments, scene splits and
data-specific thresholds. The local aligned diagnostics and official
score receipts have separate entry points. Use public development assets and
the [official evaluator documentation](https://www.tanksandtemples.org/)
to provision a new scene.

## First ten-method milestone

The count below treats model variants as one method family. The five common
methods and TensorFlow MVSNet have archived 49-view real fusion and evaluation.
BridgeMVS low adds archived author-native real reconstruction evidence. Its
high variant remains at launch-plan validation.

| Method | Verified execution evidence | Real reconstruction and scoring | Training and resume evidence |
|---|---|---|---|
| MVSNet | Native synthetic and original TensorFlow weight restore with 49 real references | Native-grid fusion and independent laser diagnostic | Native training and resume |
| CasMVSNet | Native and author-weight execution on real scenes | Five-scene common score and author filter diagnostic | Native training and resume |
| UCS-Net | Native training and author-weight real prediction | Five-scene common score | Native training and resume |
| PatchmatchNet | Author-weight real prediction | Five-scene common score and author filter diagnostic | Pending |
| GeoMVSNet | Author-weight real prediction and numerical controls | Five-scene common score and author PCD alternative | Pending |
| MVSFormer++ | Pinned author weights, real prediction and FlashAttention controls | Five-scene common score | Pending |
| BridgeMVS | Source pinned, low historical real run, separate high launch plan | Historical low author-native reconstruction | Pending |
| MonoMVSNet | Source pinned, historical 196 prediction artifacts and launcher contract test | Full target-cohort reconstruction and independent score pending | Pending |
| GoMVS | Pinned source and untrained synthetic forward | Real weights and deployment normals pending | Pending |
| COLMAP | Calibrated workspace fixture and dense launch plan | CUDA PatchMatch and real dense fusion pending | Not applicable |

The current scope contains seven method families with real reconstruction
evidence and five within the common 25-cell cohort.

[External geometry, fixed cameras and deployment normals](EXTERNAL_INPUTS.md)
