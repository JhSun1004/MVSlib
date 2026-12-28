# Add a trainable cost regularizer

A cost regularizer receives a tensor shaped `[B,C,D,H,W]` and a Boolean validity tensor shaped `[B,D,H,W]`. It returns higher-is-better logits on exactly the same depth and pixel grid. Register a factory with `@register("regularizer", "name")`. The built-in plane sweep supplies the input channels, hidden width and level count.

[The tutorial regularizer](../examples/custom_cost_regularizer.py) applies a stem and residual 3D convolutions. It zeros invalid cost entries before convolution. The shared posterior normalization masks invalid candidates again. Its launcher imports the registration once and delegates to the normal CLI. Config files select names from the registry without importing arbitrary Python modules.

```bash
python -m pip install '.[torch]'
python -m mvslib demo runs/tutorial-train --seed 0
python -m mvslib demo runs/tutorial-score --seed 17
python examples/custom_cost_regularizer.py --threads 2 train \
  --config configs/ablations/tutorial_regularizer.yaml \
  --scene runs/tutorial-train --out runs/tutorial-model
python examples/custom_cost_regularizer.py --threads 2 reconstruct \
  --config configs/ablations/tutorial_regularizer.yaml \
  --scene runs/tutorial-score --checkpoint runs/tutorial-model/model.ckpt \
  --out runs/tutorial-reconstruction
python tools/evaluate.py --cloud runs/tutorial-reconstruction/fusion/cloud.ply \
  --reference runs/tutorial-score/reference.npy
```

For a paired comparison train the FPN variance baseline for the same steps and seed, then pass that run's PLY as `--baseline`. Ensure a new JSON report includes query gains and losses at the same thresholds.

| Switch | Compatibility rule |
|---|---|
| Terminal confidence on fixed probability | A direct diagnostic if retained logits and probabilities are unchanged. A threshold may require calibration. |
| Final readout on fixed posterior | A direct diagnostic when evaluating existing predictions without feeding the result back into the graph. A different intermediate readout seeds later candidates and requires matched retraining. |
| Uniform, cascade and uncertainty candidates | Same tensor interface. Changes the learned training distribution and geometry, so compare after retraining. |
| Variance to group correlation | The matching and aggregation pair changes feature channels and cost statistics. Rebuild and retrain the regularizer. |
| New 3D cost regularizer | Same input/output contract can preserve data and loss code. Parameter differences require a new optimizer and checkpoint. |
| Masked native path to an author compatibility path | Choose the dedicated architecture and its corresponding checkpoint. Direct native checkpoint reuse is incompatible. |

A plugin test should exercise forward and backward, preserve shape and units, reject incompatible channels or missing keys, and check all-invalid rays. State which consumers would see different candidate ranges or features.

## Inspect and train a new component

Set `model_options.retain_evidence: true` for the native plane-sweep models. Each `StagePrediction` then exposes source-ordered `features` ([B,V,C,h,w]), `evidence` ([B,V−1,C,D,h,w]), and `pre_regularization` ([B,C,D,h,w]). The cost channels can differ from feature channels. `view_support` masks the source evidence, `proposal_valid` marks the supplied slots and `candidate_valid` records usable slots after reprojection. `logits` contains the regularizer output and `probability` the masked posterior. This opt-in retains graph-connected tensors. Detach them before export and use a small number of references.

Register a training objective with `@register("loss", "my_loss")`. It receives the calibrated batch, prediction and the remaining training options. Return a scalar differentiable loss, summed absolute error in metres and an integer valid-pixel count as tensors. For a minimal objective, wrap `depth_supervision` and rescale only the first return value. Select it with `training.loss`. Install the trusted plugin with the same launcher pattern shown above.

```yaml
training:
  loss: masked_depth
  freeze: [extract]
  parameter_groups:
    - prefix: regularize.0
      lr: 0.0002
  lr: 0.001
```

Names are parameter paths or module path prefixes. Freezing disables parameter gradients and optimizer updates. Stateful buffers such as BatchNorm running statistics still follow the model training mode. Explicit learning-rate groups must be disjoint. Remaining trainable parameters use the main learning rate. Resume preserves the objective configuration, group order, learning rates and frozen prefixes.

## Supply camera-Z samples for a controlled experiment

The independent MVSNet and Cascade models accept `candidate_overrides` at forward time. Keys are feature strides. Values are camera-Z metre tensors shaped `[B,D]` or `[B,D,Hs,Ws]`, optionally paired with a same-shaped Boolean mask. The actual candidate count can differ from the config at that stage. Later stages consume the selected stage's normal posterior state. Supplied tensors remain differentiable, and unsupported or masked slots receive no posterior mass.

```python
# batch contains calibrated RGB, intrinsics, poses and metre depth bounds.
axis_m = batch.bounds.new_tensor([[0.45, 0.52, 0.60, 0.65]])
prediction = model(batch, candidate_overrides={4: axis_m})
```

This is a fixed-input intervention on the native plane sweep. External author adapters and author checkpoint layouts keep their declared candidate schedules. Use the same model, input manifests, and evaluation protocol to measure the effect of an override. Validate slot ordering and feature grid shape first.

Use `python tools/prediction_delta.py baseline_maps changed_maps report.json` to compare same-manifest predictions before fusion. The report provides depth and confidence quantiles, threshold exceedances, confidence gate gains and losses and pixel locations of per-view maxima. Inspect paired 3D coverage with the [DTU protocol](FULL_SCENE_REPRODUCTION.md#dtu-point-cloud-evaluation) after independent fusion.

## Independent sparse matching and candidate ranks

`mvslib.neural.research.SparseMatches` accepts RoMa or another external
matcher's per-source correspondences. Convert matcher coordinates to xy pixel
centres on the grids represented by the supplied intrinsics before constructing
the object. Preserve physical source IDs and use a separate Boolean mask for
missing correspondences. The helper validates slot order and returns
`[B,S,N,D]` reprojection residuals in source pixels, confidence and geometric
validity. Set the input mask for off-image matcher observations. The function
applies the calibrated relative rigid transform with metre translations and
reference camera-Z candidates. Keep the optical evidence separate from native
photometric cost or posterior probabilities until an explicit aggregation
policy combines them.

```python
from mvslib.neural.research import SparseMatches, rank_candidates, sparse_match_evidence

matches = SparseMatches(view_ids[:, 1:], ref_xy, src_xy, matcher_confidence, match_valid)
evidence = sparse_match_evidence(matches, depth_m, candidate_valid, K, world_to_camera, view_ids)
ranked = rank_candidates(-evidence.residual_px.movedim(-1, 1), depth_m.movedim(-1, 1),
                         evidence.valid.movedim(-1, 1))
```

Ranking retains original slot order on ties and marks missing ranks with `-1`.
For differentiable optimization use the residuals or the gathered scores.
The discrete ordering is piecewise constant. Fusion plugins receive full
prediction maps through the existing fusion interface. Compare plugin-produced
clouds through a fixed evaluation reference and retain the common fusion arm.

## Controlled 2×2

Use the [axis and readout fixture](../configs/ablations/axis_readout_fixture.yaml)
with `tools/ablate.py`. The manifest can also reference your own base configuration.

```yaml
base: base.yaml
parameter_tolerance: 0
factors:
  axis: {hypothesis: inverse}
  readout: {regression: local_peak}
```

The base levels come from `base.yaml`. The runner constructs four arms,
validates parameter counts and input manifests, and reports the conditional
effects and interaction `y11 - y10 - y01 + y00` for depth and point metrics.
Leave fusion parameters and the reference fixed. With `--checkpoint` and
`--sha256`, report the result as a frozen intervention. Use a separately
versioned training experiment for adaptation or retraining.
