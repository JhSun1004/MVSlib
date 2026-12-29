# Multi-scene DTU benchmark

Fix the five method IDs, scene population, recipe, evaluator settings and
paired baseline in a cohort manifest before producing predictions. Each named
scene has role `train` or `validation`. Only attach independently admitted
scenes with complete reference assets. Use the calibrated batch recipe, author
checkpoint, seed and backend consistently for each method across all scenes.
Keep original author preprocessing and fusion in separate reports.

## Scoring and aggregation

Produce a per-scene report with the
[sealed benchmark CLI](ALGORITHM_PLATFORM.md#sealed-scoring). For each admitted
scene, retain its camera manifest, ordered physical views and verified common
recipe. Package independent laser, observation mask and plane hashes. A separate
aligned label receipt supplies depth MAE and valid coverage when available.
Make the cloud seal before opening reference assets for scoring. The
hash-checked `tools/prepare_dtu_common_scene.py` writes the registered
512×384 images, scaled intrinsics and ordered graph from the admitted
DTU light-3 RGB files and camera receipt. A real scan2 replay of this
preparation matched the existing output at all 99 files.

For a resolution ablation, prepare each grid from the original RGB. The
default width of 512 preserves the archived recipe. Use width 768 or 1024
to apply the centre-aware relative camera affine from that anchor.

```bash
python tools/prepare_dtu_common_scene.py --rgb-root "$RAW_RGB" \
  --cams "$RAW_CAMERAS" --pairs "$PAIRS" --seal "$INTAKE_SEAL" \
  --width 1024 --out runs/scan17-1024
```

Use one prediction per model, scene and grid. Fuse it twice, with 1 px and
with a gate equivalent to the 512 baseline in normalized image coordinates
(1.5 px at width 768 and 2 px at width 1024). Keep the other fusion inputs
and thresholds fixed. Pair both clouds with the same model's sealed 512
cloud and score against the same fixed reference population. Record
peak allocated GPU memory and separately measured stage durations.

Export the paired effects from the scored receipts with
`python tools/compare_dtu_resolution.py resolution-manifest.json --out runs/resolution-report`.
Declare each comparison under `pairs` with `scene`, `model`, and `width` (768
or 1024). Set `receipt` to an object with `path` (relative to the manifest)
and `sha256` after the fixed-query score is sealed. Its run IDs are
`grid512`, `fixed768`, and `angle768` for width 768, or `grid512`,
`fixed1024`, and `angle1024` for width 1024. Declare pending comparisons
without a receipt. Before scoring, record the prediction digest used by
each fusion arm alongside the run configuration.

The fixed-gate change from 512 splits into two within-model contrasts.
The higher-grid equivalent-gate result minus the 512 result measures the
grid change under a matched angular rule. The higher-grid fixed result
minus the higher-grid equivalent result measures the gate change with
the same prediction. The grid contrast includes feature extraction and
matching, depth estimation and the change in pixel sampling density.
Isolating feature matching alone requires an additional diagnostic on
predictions before fusion, scored on the same independently referenced rays.

Run `python tools/compare_dtu_depth_rays.py ray-manifest.json --out ray-score.json`
after sealing a visibility-qualified reference sample for each nominated
physical view. The manifest records `scene`, `model`, `role`, `unit` (`mm`),
`reference_protocol`, and `views`. Each view records `ref`, `anchor_camera`,
`reference_rays`, and `grids` keyed by `512`, `768`, and `1024`. Each grid
contains a `camera` and a pre-fusion `prediction` NPZ with `z_mm`. File
records contain relative `path` and `sha256`. A reference-ray NPY contains
unique rows `(u512, v512, camera_Z_mm)` obtained independently of the depth
predictions. The diagnostic reports per-grid coverage and depth error on
the common valid subset. Keep the reference generation and visibility
protocol in the receipt; a sparse laser projection does not provide dense
ground truth.

Run the cohort tool on a manifest with the following structure:

```json
{
  "methods": ["casmvsnet", "ucsnet_author", "patchmatchnet", "geomvsnet", "mvsformerpp"],
  "baseline": "casmvsnet",
  "fusion_protocol": "mvs_common_fusion_mm",
  "common_recipe": {"rgb_size": [512, 384], "source_views": 4, "votes": 2},
  "evaluation_policy": {"radius_mm": 0.2, "patch_mm": 60, "strict_mean_cutoff_mm": 20, "seed": 2020},
  "scenes": [{"scene": "scan2", "role": "train"}]
}
```

Record all relevant calibration, sampling and fusion parameters in
`common_recipe`. Once a scene has a verified score, add an identical
`verified_recipe` and its `receipt` with `path` and `sha256`. A missing
receipt remains an explicit missing cell.

```bash
PYTHONPATH=. python tools/aggregate_dtu_cohort.py cohort-manifest.json --out fresh-report
```

The tool exports per-scene CSV and JSON, and a separate equal-weight
scene macro for the full registered population. Missing cells suppress the
macro. Optional metrics retain a denominator and have an empty macro when
any registered scene lacks that metric. Coverage gains and losses use a
paired shared reference. Report both raw counts and fractions of the fixed
queries. Use the fractions when the query counts vary across scenes.

## Same-view diagnostics

Use one nominated calibrated camera and a common clipping distance with
`tools/render_cloud_comparison.py`. Set `--rgb-out` to render PLY color at
the same visible z-buffer winners as the error map, and `--failures` to
summarize the worst 32×32 tiles. The error is the Euclidean distance from a
visible predicted point to its nearest laser point. Tile diagnostics depend
on the nominated camera and display threshold. Keep them alongside the
scene-level evaluation, which uses its own observation mask and population.

## Recent methods

BridgeMVS Table 1 distinguishes two DTU variants. The 0.268 mm row uses
BridgeMVS and the low-resolution recipe. DTU training uses five views at
512×640 H×W for 15 epochs, and evaluation uses five at 832×1152 H×W.
The 0.262 mm row uses BridgeMVS*, trained on DTU for 10 epochs at
1024×1280 H×W with five views and evaluated at 1152×1600 H×W with five.
Both use dynamic fusion. The mixed DTU and BlendedMVS fine-tune is a
separate training setup. The author lists separate DTU low and high
checkpoints. Bind the exact artifact when running either variant.
[Paper §4.2–4.3](https://arxiv.org/html/2611.30787v1#S4) ·
[Author evaluation instructions](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/README.md#evaluation)

For GeoMVSNet, lock the two input recipes separately before applying the
author and common filters. Compare native grids, candidate endpoints,
camera matrices and checkpoints before attributing a distance change to
fusion. An Open3D CPU diagnostic can apply the author voting thresholds
to existing predictions with `tools/fuse_geomvs_author.py --backend open3d-cpu`.
It pairs with the common-depth cloud and isolates the fusion choice.
This does not establish parity with the authors' native input grid and
CUDA run. [Pinned recipe](BENCHMARK_REPLAY.md#geomvsnet-parity-gates)

### Author-runtime planning

| Method | Public inputs and source terms | Deployment gate |
|---|---|---|
| BridgeMVS | DTU low/high and T&T checkpoints, Python 3.10 and Depth Anything V2 ViT-B. MIT top level, with separately noticed Depth Anything V2 and ContMix portions. [Author source](https://github.com/JianfeiJ/BridgeMVS) | Select the correct checkpoint and preserve MVS/MDE outputs separately. Reuse sealed low-resolution predictions and clouds when the requested recipe matches. |
| GoMVS | DTU/T&T weights and Omnidata normal maps as described by the MIT author source. [Author source and normals](https://github.com/Wuuu3511/GoMVS#-normal-maps) | Match the physical view, preprocessing transform, normal convention and encoder weight provenance before the first reference. Synthetic CPU evidence remains a separate status. |
| MonoMVSNet | Author Python 3.10.8 runtime, DTU and blended weights, separate Depth Anything V2 ViT-S and TEED. MIT top level. [Author source](https://github.com/JianfeiJ/MonoMVSNet) | Isolate xFormers when reproducing the paper's memory path. Pin and test both external priors. |
| MVSMamba | Author PyTorch 1.13.1/cu117, published checkpoint links, MIT top level. [Author source](https://github.com/JianfeiJ/MVSMamba) | Confirm the compiled scan backend and version before GPU booking. |
| CasDiffMVS | Apache-2.0 author source and multiple distinct checkpoint releases. [Author source](https://github.com/cvg/diffmvs) | Choose a specific DTU artifact, pin the random seed and denoising schedule. Keep optional VGGT and COLMAP preprocessing as separate identities. |
| MVSAnywhere | Hero model and variants under the applicable source/weight terms. Top-level license is non-commercial. [Author source and license](https://github.com/nianticlabs/mvsanywhere) | Verify permitted evaluation use and the actual pretrained variant. Export calibrated depth explicitly. |

Review redistribution separately for each weight and dataset artifact.
Budget one locked reference before allocating a complete scene to a new
runtime. The paper and legacy runs supply calibration points for estimates.
