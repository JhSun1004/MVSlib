# External research integration

Pin MVSlib at `e6ac36c34e120e667ca5daa00f720c48324771b8` when using
the interfaces below. Application repositories can keep their own
environment, weights, data, and experiment manifests. Use the public
example as a small integration check.

```bash
PYTHONPATH=. python examples/calibrated_evidence.py
```

The example uses one reference, two physical source IDs, and a masked
candidate axis. It reads native stage state, projects independent sparse
matches against the same calibrated candidates, then ranks the resulting
residuals. The first source selects slot 2 and the absent second source
selects index −1. See [the executable example](../examples/calibrated_evidence.py).

## Native stage and sparse evidence

| API | Input and output contract |
|---|---|
| `MVSBatch` | RGB float [0,1] in `[B,V,3,H,W]`, integer-centred intrinsics, world-to-camera metre translations, camera-Z bounds in metres. Slot zero is the reference. Keep physical int64 source IDs, source ordering and Boolean masks. |
| `PlaneSweepNet.forward(..., candidate_overrides={stride: (z, valid)})` | Per-stride `[B,D]` or `[B,D,h,w]` candidates with a matching Boolean mask. Valid slots are positive, finite and strictly increasing in camera-Z metres. Inverse-depth sampling still supplies the resulting Z values. |
| `StagePrediction` | `proposal_valid` describes the input axis, `candidate_valid` usable posterior support, and `view_support` per-source projection support. `logits` and `probability` have shape `[B,D,h,w]`. Set `retain_evidence=True` to retain features, per-source evidence and `pre_regularization`. Enable retention only on the references and scales needed for analysis. |
| `sparse_match_evidence` | External source-specific xy observations in `[B,S,N,2]`. Convert RoMa or other matcher coordinates to the integer-centred pixel grids represented by the given intrinsics and mask off-image observations. Pass camera-Z proposals in `[B,S,N,D]`. The output gives independent per-source pixel residuals, confidence and validity; retain all three for subsequent aggregation. |
| `rank_candidates` | Rank larger scores first along dim 1. Move the candidate axis explicitly if needed. For residuals pass negative residuals and the supplied valid mask. Ties follow original slot order. Missing ranks have index −1 and zero payloads. |

Choose the feature-grid intrinsics from the stage for feature-grid
coordinates. For RGB-grid coordinates use the batch intrinsics. Relative
poses are unchanged. Use identical crop and resize conventions for the
match coordinates and intrinsics. Provenance should record the matcher
version, match file hashes and ordered physical IDs. Candidate slots are a
discrete ranking, while valid residuals can carry gradients. The example
gathers the proposal mask; downstream policies can additionally require
native per-view support. Keep that policy explicit.

## External plugins and fusion

Put registration in a separately provisioned package, for example
`local_extension.registration`. The public [registration example](../examples/public_plugin.py)
shows a volume builder that keeps the same per-source channel layout.
An external builder returns `WarpedVolume` and leaves the scene's source
order intact. A registered regularizer consumes calibrated cost and usable
candidate support per the [component tutorial](COMPONENT_TUTORIAL.md).

A fusion plugin declares a unique protocol string through
`@register("fusion", "my_fusion", contract="local_fusion_mm_v1")`.
Its arguments are `views, pairs, depths, parameters`. Camera translations
and exported `z_mm` are in millimetres. `depths[ref]` is the
`(z_mm, confidence)` pair and invalid exported depth is zero. Return
finite, aligned `(xyz_mm, rgb)` arrays of shape `[N,3]`, with RGB in
[0,1]. The engine validates the scene and recorded preprocessing against
the prediction manifest before fusion.

```yaml
fusion:
  backend: plugin
  method: my_fusion
  votes: 2
```

Create a schema-1 [plugin lock](RESEARCH_FRAMEWORK.md#private-package-lock)
covering the registration file, import parent initializers and local
helpers. Keep the lock and data paths in the application workspace. Reuse
the recorded identity when resuming or evaluating a checkpoint.

```bash
mvslib-torch --plugin local_extension.registration --plugin-lock "$PLUGIN_LOCK" \
  fuse --config "$FUSION_CONFIG" --scene "$SCENE" \
  --predictions "$PREDICTION_DIR" --out "$FRESH_FUSION_DIR"
```

An explicitly selected plugin executes trusted Python in the current
process. The lock verifies the declared files. Pin dependencies and
external executables separately. Keep checkpoint loading and external
source access within the caller's approved environment.

## Paired evaluation

Use the same scene and ordered sources, weights, seed, and nominal
projection budget across a frozen factorial. Preserve an explicit common
fusion arm with fixed parameters and keep author or custom fusion protocols
identifiable. Seal candidate selection and fusion inputs before opening
held-out reference data for scoring. Pass the same sealed world-frame
reference and thresholds to the paired evaluator.

Use the [factorial fixture](../configs/ablations/axis_readout_fixture.yaml)
as a template. `tools/ablate.py` can apply a frozen checkpoint or matched
retraining on distinct training and scoring scenes. A short adaptation
experiment needs its own checkpoint lineage, trainable parameter list, and
step budget. Include all four cells and the interaction when reporting
a mechanism comparison.
