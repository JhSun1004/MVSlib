# v0.2 release candidate notes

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
