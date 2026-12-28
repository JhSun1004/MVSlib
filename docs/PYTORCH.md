# PyTorch research API

The optional `torch` extra enables `mvslib.neural` and the `mvslib-torch` commands. Install the PyTorch build for your CPU or CUDA environment before installing the extra if you need a particular runtime.

```bash
python -m pip install -e '.[torch]'
python -m unittest discover -s tests -v
```

```mermaid
flowchart LR
    Data["Calibrated RGB, cameras and pairs"] --> Batch["MVSBatch"]
    Batch --> Models["Model registry"]
    Models --> Sweep["MVSNet / CasMVSNet plane sweep"]
    Models --> Custom["Independent nn.Module"]
    Sweep --> Stages["Stage candidates, evidence and depth"]
    Stages --> Prediction["Image-grid depth and confidence"]
    Custom --> Prediction
    Stages --> Train["Masked loss and optimizer"]
    Prediction --> Train
    Prediction --> Fusion["Common geometric verification and PLY export"]
    Fusion --> Score["Fixed-reference 3D diagnostics"]
```

## Data and camera conventions

| Field | Contract |
|---|---|
| `rgb` | Float `[B,V,3,H,W]` in [0,1]. RGB grid is already undistorted. |
| `K`, `world_to_camera` | `[B,V,3,3]` and `[B,V,4,4]`. OpenCV pinhole, integer pixel centers, proper rigid world-to-camera transforms. |
| `view_ids`, `view_valid` | Int64 physical IDs and boolean padding flags, both `[B,V]`. Slot 0 is the reference. Other slots retain pair-file order. Active IDs are distinct and need not be contiguous. |
| `bounds` | `[B,2]` near/far positive camera-Z. Camera translation and all neural depth values use metres. |
| `pixel_valid` | Optional boolean `[B,V,H,W]`. Pixel masks exclude candidate support and zero masked RGB before feature extraction. |
| `target`, `target_valid` | Optional image-grid depth and boolean training mask, both `[B,H,W]`. Model forward uses images and cameras. Training loads labels explicitly and masks invalid targets. |
| `intrinsics`, `stride` | Pyramid cameras sample RGB centers at `(s*x,s*y)`. Intrinsic rows 0 and 1 divide by stride `s`. Use `scale_intrinsics` for external affine scale/crop adjustments. Standard half-pixel resize uses translation `(s-1)/2` per scaled axis. |
| `candidates`, `proposal_valid` | Strictly ascending positive camera-Z within each pixel's valid slots. Modules can return a global `[B,D]` or per-pixel `[B,D,h,w]` axis, optionally paired with a boolean mask. Inverse-depth sampling is still stored in ascending Z. Nonfinite/negative candidates become invalid and their stored depth is zero. |
| `view_support`, `evidence` | Validity `[B,V-1,D,h,w]` follows source slots. The matching module receives warped features and can produce `[B,V-1,C_or_G,D,h,w]`. Set `model_options.retain_evidence: true` to keep valid evidence in stage outputs for diagnostics. |
| `logits`, `probability` | Raw higher-is-better logits and separately masked probability `[B,D,h,w]`. For isolated MVSNet semantics, logits correspond to negative regularized cost. A supported ray sums to one. Unsupported rays have zero probability, depth and confidence. |
| `depth`, `confidence` | Camera-Z metres and a method-specific score. Stage grids are `[B,h,w]`. The final `Prediction` has `[B,H,W]`, origin-aligned bilinear depth with validity normalization and nearest-anchor support. |
| Fusion | Calibrated ordered camera graph, original RGB, camera-Z and confidence at the RGB grid. Export stores `z_mm` and `confidence` in per-view NPZ. Common fusion produces world XYZ in mm and RGB in PLY. |

Warping is differentiable in source features, depths and camera matrices. It uses bilinear sampling with `align_corners=False` and the corresponding half-pixel grid conversion. Projections behind the camera, outside the usable image or into a masked bilinear footprint lack support. Camera operations, variance, logits-to-probability and losses use FP32 under AMP. Standalone double-precision warping supports gradient checks. The engine supports CPU FP32 and opt-in CUDA FP16 training with gradient scaling. CUDA AMP behavior requires the GPU acceptance run.

Batches may pad the view dimension with `view_valid`. Padded views do not enter feature normalization. Each batch shares one spatial extent and one stage D per model. The reference runtime processes one reference at a time, so source counts and image shapes can vary between samples.

## Data layout

For custom scenes, use the calibrated layout in the main README. Depth files in `labels/` are NumPy `.npy` or grayscale unit-scale `.pfm`, at the image resolution. An optional `masks/00000000.npy` contains a boolean training mask. Camera file bounds are interpreted in `data.unit` alongside translation and labels. A configured `data.bounds: [near, far]` overrides the camera bounds. Two camera depth fields mean minimum and interval. The adapter uses `depth_count` and `interval_scale` to recover the last sampled depth. For four fields under unit scale, it uses the explicitly supplied far bound.

`data.dataset: dtu` accepts preprocessed DTU inference scenes with per-scan `images`, `cams` and `pair.txt`. For author-style preprocessed training, configure `data.dataset: dtu_train`, an explicit list `data.scans` and optional `data.lights` (default `[3]`). Pass the DTU common root to `--scene`. The reader uses `Cameras/pair.txt`, `Cameras/train`, `Rectified/<scan>_train` 640×512 RGB, and `Depths_raw/<scan>` PFM/mask PNG. It maps zero-based camera IDs to the one-based rectified image names. It applies the half-resolution center crop to labels and multiplies quarter-resolution training K rows by four for the RGB grid. Use a separate inference config with the same model options for inference.

## Replace stages or register a model

Experiment configs support relative `extends` and mapping overrides. A pure configuration experiment can set `hypothesis: adaptive`, `matching: groupwise_correlation`, `aggregation: weighted` and `regression: local_peak`. The `aggregation: groupwise_correlation` shorthand chooses the correlation matcher and weighted source aggregator. The [example ablation](../configs/ablations/cascade_correlation.yaml) starts from the fixture cascade.

Place new components in a Python package and import them inside a trusted launcher. For a new model, register a factory with `@register("model", "my_model")`. It receives `model_options` and returns an `nn.Module` accepting `MVSBatch` and producing `Prediction`. An independent graph can return an empty stage tuple and train with its image-grid prediction. Whole-network adapters can add an engine when the method jointly predicts all views or needs a custom training objective. Treat resampling, transforms, probability semantics, normalization and loss as part of the method.

For the plane-sweep model, feature factories take `width` and expose a stride-to-channel mapping called `channels`. They return stride-keyed feature tensors for packed active views. Regularizer factories take input channels, base width and downsampling levels. They return higher-is-better raw logits given the aggregated volume and candidate validity. Functions for candidate generation, matching, aggregation, depth readout and confidence are documented at their definitions.

## Run outputs and protocols

Training writes resolved config and input digests, step-wise depth errors and a resumable checkpoint with model, optimizer, AMP scaler and PyTorch RNG states. Resume into a new output directory using the same ordered scene content, model, seed, and optimization configuration. Extend `training.steps` to continue. For reproducible fresh environments pin the PyTorch, NumPy and platform versions. Timings are synchronized GPU forward time, CPU fusion time and end-to-end training wall time. Peak CUDA memory is allocator peak, excluding non-PyTorch allocations, and is absent on CPU.

Common fusion verifies source depths with a round trip and configurable absolute mm/pixel thresholds. The resulting point cloud uses the original verified reference samples. Use a PLY viewer for spatial inspection or read the NPZ maps for per-view plots.

`evaluate` reports depth MAE over valid predicted and labeled intersections plus label coverage. Cloud diagnostics report inclusive threshold precision, recall, and F with raw symmetric nearest-neighbor distances. `--baseline` counts fixed reference row gains and losses; `--thresholds-mm` changes the threshold list. `benchmark` enforces shared dataset and fusion configuration. Official DTU requires its observation masks, ground plane, sampling and scoring. RobustMVD has its own source-view ordering, clipping, alignment, datasets and metrics. Report those runs under their pinned evaluators.

## Scope of the two native models

MVSNet here implements the shared CNN, calibrated sweep, variance, 3D encoder-decoder, depth expectation and supervised optimization. CasMVSNet also implements the three-stage FPN, detached scheduled local hypotheses, per-stage 3D regularizers and weighted Smooth L1. The models use a common masked-border policy and the documented image-grid geometry. They use independent parameter names and weights, PyTorch feature normalization, anchored resampling and common fusion. Optional paper refinement and TensorFlow checkpoint conversion remain future work. The fixture configs reduce widths and depth counts for CPU testing. [Method provenance and verified upstream boundaries](METHOD_MATRIX.md)

## Custom datasets and distributed model integration

A custom `Dataset` can return one `MVSBatch` with B=1 per item. Use `DataLoader(dataset, collate_fn=collate_mvs)` to combine samples on a common spatial grid and pad source slots with boolean validity. The tensor batch can be passed to a native model wrapped in PyTorch DistributedDataParallel. A distributed application owns process-group initialization, `DistributedSampler.set_epoch`, rank-aware checkpointing and metrics reduction. The built-in CLI remains single-device. The author compatibility graph has a B=1 input constraint.

For adding a model, define an `nn.Module` that accepts calibrated `MVSBatch` and returns `Prediction`. Register its factory under `model`, create a YAML entry, and test both a CPU backward pass and valid/invalid reference export. New components should declare channel and candidate conventions and test support masks, finite gradients and behavior under view padding. Training configurations that change proposal, matching or regression distributions get new checkpoints.

If a model refuses an author checkpoint, compare model names, graph versions and input normalization before retrying. For empty geometric fusion, inspect input units and image-grid camera alignment, then read confidence and support maps. Record threshold changes as new experiments.
