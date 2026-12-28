# Component adaptation boundaries

The adapters below were reviewed against the pinned author sources, without loading their weights. The three methods remain source-indexed. A compatibility fixture for an independent MVSlib block cannot establish author parity.

| Method | Entry point | Plausible isolated reuse | Coupled boundary |
|---|---|---|---|
| BridgeMVS | `StageNet`, `BDF.forward(regularized_cost, mono_feature)` | Calibrated scene ingestion, source matching traces, depth export, common fusion | BDF returns a refined cost and updated monocular features. The stage passes both monocular decoder state and detached inverse-depth windows forward. Keep the 5-D cost, DPT feature grid, downsampling divisibility, lattice sizes, and both outputs. |
| MonoMVSNet | `MonoMVSNet.forward(imgs, imgs_raw, proj_matrices, depth_values)` | Scene preparation, ordered source IDs, metric camera-Z export | The graph uses raw reference RGB for edge guidance, a separate image stream for features, normalized relative monocular depth, and a separate hypothesis grid for CVPE. MDDS uses incoming depth and confidence to update later windows. |
| GoMVS | `GCACostRegNet.forward(x, d, normal, intri)` | Calibrated projection, per-source evidence probes, finite geometry conditions, final depth export | GCA acts on aggregated costs using camera-grid normals, reference intrinsics and metric depth planes. It interpolates among neighboring depth axes using the first interval, so arbitrary nonuniform hypotheses are outside this unchanged implementation. Detached source weights propagate through stages. |

## Where each interface fits

- **Candidate slots.** Native `PlaneSweepNet.forward(..., candidate_overrides={stride: (axis, mask)})` overrides a named feature stride. `axis` is camera-Z metres, either `[B,D]` or `[B,D,h,w]`, and valid slots increase along depth. Treat native author disparity ordering or independently maintained grids as adapter concerns. An inverse or nonuniform axis passed through the GoMVS affine index formula changes the meaning of its regularizer.
- **Per-source evidence.** `VolumeInput` carries features, geometry, the selected axis and Boolean support signals. A `volume` callback outputs source-ordered `WarpedVolume`; a `matching` implementation and an `aggregation` implementation declare compatible layouts and channel counts. Use this boundary for GoMVS view-weight measurement. GCA runs after reduction. BridgeMVS's BDF and MonoMVSNet's CVPE require their own boundaries in the author graph.
- **Regularization.** Native regularizers accept `(cost, usable_mask)`. A GoMVS adapter needs `cost, depth_axis, camera_normals, intrinsics`. A BridgeMVS adapter needs paired cost and monocular state and must expose both outputs. Keep these integrations in whole-model or explicit stage orchestration until those tensors have typed operators of their own.
- **Export.** A unified `MVSBatch` accepts native data after an explicit camera transform. Preserve author slot order, settings, score semantics, graph-specific raw outputs, and fusion inventory in the author path. Build a common evaluation record independently.

## Acceptance before numerical support changes

1. BridgeMVS. Pin the DPT weights and decoder settings. Test stage cost and monocular state on a valid `D,H,W` lattice, reject a nondivisible lattice and compare both updated outputs against the original graph before propagating them.
2. MonoMVSNet. Retain raw and normalized RGB, reference-only mono state, edge thresholds, and camera/depth grids for CVPE and MDDS separately. Test a flat monocular proxy, edge boundary, invalid views and ordered source perturbations before plotting reference-aligned depth.
3. GoMVS. Test frontoparallel and tilted normals, camera-frame signs, unit-scale invariance, finite normal support and a uniform physical axis. Hold source-ordered weights and fusion fixed when measuring the effect of geometry-conditioned regularization on a real scene.

The current unweighted tests cover framework-level masks, per-source projection, arbitrary native slots and fixed-weight readout changes. They do not execute BDF, CVPE/MDDS or GCA from the author projects.

[BridgeMVS author graph](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/models/bridgemvs.py) · [BDF](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/models/bdf.py) · [MonoMVSNet author graph](https://github.com/JianfeiJ/MonoMVSNet/blob/04858189f0f69b9299750a7c5d2fd168c64086e7/models/monomvsnet.py) · [GoMVS cost regularization](https://github.com/Wuuu3511/GoMVS/blob/3ff3c51603480247e39889496c6a2caaaa00fe95/models/gca_module.py)
