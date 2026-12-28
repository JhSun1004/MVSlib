# Historical v0.2 release candidate notes

The released licensing scope and external sources are recorded in the [provenance audit](THIRD_PARTY.md). The remainder of this page records the candidate review.


v0.2 adds an optional trainable PyTorch stack alongside the v0.1 CPU reference CLI. The native entry points support calibrated scenes, variable source slots, logged training and recovery, prediction export, fusion, and fixed-query scoring. The author FPN compatibility path preserves the published CasMVSNet graph and checkpoint. The MVSFormer++ runner calls the pinned external author graph, holds checkpoint loading to strict tensor compatibility and exports a typed four-stage trace. The DTU scoring command requires laser assets, an observation grid, and a ground plane.

The PyTorch optional install remains `.[torch]`. Use `.[repro]` for the author and DTU examples and `.[torch,logging]` for TensorBoard. The older CPU commands keep their original data layout. Native MVSlib checkpoints, converted CasMVSNet author checkpoints, and external MVSFormer++ checkpoints are distinct formats. Resume still checks model identity, seed, optimizer settings and input manifests. Inference resources are reported per run; when a CasMVSNet oracle is loaded alongside the compatible model, peak allocator memory covers both graphs.

## Review sequence

1. [PR #1](https://github.com/JhSun1004/MVSlib/pull/1) introduces the shared foundation on main.
2. [PR #2](https://github.com/JhSun1004/MVSlib/pull/2) adds v0.2 engineering acceptance, checkpoint-backed integrations and independent TRAIN scoring on top of the foundation.
3. [PR #3](https://github.com/JhSun1004/MVSlib/pull/3) is v0.3 model expansion, downstream of v0.2.

Preserve commit ancestry during the staged merge to avoid replaying the foundation in later PRs. Once each parent lands, retarget and review its successor against main, compare the changed-file list and verify its checks on the new merge base. Keep base branches until their dependents have been retargeted. If a maintainer selects squash, explicitly transplant the child-only commits instead of assuming ancestry has been preserved.

## Provenance and remaining gates

- MVSlib's CPU/reference and native torch registries serve different tensor contracts. The author CasMVSNet compatibility graph reuses Torch feature and regularization layers, with separate zero-padded geometry, candidate interpolation and decoding semantics. A unified checkpoint ABI would break the released author weights.
- Third-party checkpoints, source, images and assets remain local or on the authorized compute environment. CasMVSNet's pinned upstream code has MIT terms. The pinned MVSFormer++ code has Apache-2.0 terms and DINOv2 dependencies and weights have their own provenance. The portable FlashAttention contract adaptation is original glue over PyTorch SDPA.
- The Python DTU score uses published dataset definitions, seeded sampling and fixed aligned geometry. A formal official Benchmark requires separate split access, official evaluator agreement and a repeatable parameter contract.
- The original MVSNet TensorFlow checkpoint workflow requires its independently provisioned author runtime. MVSFormer++ extension-backend end-to-end parity remains a separate gate.
- Apache-2.0 is the preferred review proposal. See the separate [license decision note](LICENSE_OPTIONS.md). This candidate carries no project-level license selection and creates no release or tag.

## Install and upgrade

Create a fresh Python 3.10+ environment. Install the candidate wheel by its full path. In these examples, `$WHEEL` names the built `mvslib_research-0.2.0rc1-py3-none-any.whl`.

```bash
python -m pip install "$WHEEL"
mvslib demo fixture
mvslib run fixture cpu-run --reference fixture/reference.npy
mvslib-dtu --help
python -m pip install "${WHEEL}[torch]"
mvslib-torch train --help
```

The installed commands work outside the repository. Download or copy the example YAML and its parent files before running a torch experiment there. Use `[repro]` for the supported external inference dependencies and `[torch,logging]` for TensorBoard. Select the wheel distribution of PyTorch suitable for your machine before installing the extra if your environment needs a specific CPU or CUDA build. When upgrading, retain existing run directories and checkpoints, then create new output directories. v0.1 CPU configurations continue to use the CPU CLI. The torch stack has its own YAML configuration and checkpoint formats.

## Evidence and support

| Method | Highest verified level | Evidence |
|---|---|---|
| MVSNet | L4 | Native implementation with real TRAIN optimizer updates and recovery. Original TensorFlow weights require the author runtime. |
| CasMVSNet | L5 | Native L4 training plus a separate strict author FPN path checked across all 49 references of DTU TRAIN scan2. |
| MVSFormer++ | L3 | Pinned author graph and strict author weights, four-stage SDPA inference and common fusion for 49 TRAIN references. |
| UCS-Net and PatchmatchNet | L0 | Indexed in v0.2. Implementation work travels through the v0.3 draft. |

L0 is indexed, L1 author-run adaptation, L2 independent components, L3 full forward, L4 training with recovery, L5 author-weight numerical comparison and L6 formal benchmark reproduction. L5 evidence belongs to the author-compatible path specified in the report.

See the [full-scene report](FULL_SCENE_REPRODUCTION.md) for split, cameras, preprocessing, resources, independent DTU metrics and same-reference coverage deltas. The single TRAIN scene is engineering evidence. The release candidate has no L6 methods.

## Known limitations

- The training engine accepts CPU or a single CUDA device. Exact continuation uses the same checkpoint architecture, input bytes, settings and device kind.
- Author compatibility runners require separately provisioned author code and weights. Their setup and benchmark protocols are described in the relevant reports.
- The independent scorer expects aligned millimetre clouds and the exact DTU laser, mask and plane bundle. Scores depend on thinning, masks, thresholds and fusion settings.
- The release wheel includes Python libraries, the paper catalog and installed entry points. Repository scripts, example YAML, and model research fixtures live in the checkout.

## Contributing to the candidate

Follow the [contribution guide](../CONTRIBUTING.md). Include a regression test for numerical changes, label the evidence level and record downstream checkpoint impact. Keep unpublished methods and third-party assets in their authorized locations.
