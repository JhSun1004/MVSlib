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

## Supply camera-Z samples for a controlled experiment

The independent MVSNet and Cascade models accept `candidate_overrides` at forward time. Keys are feature strides. Values are camera-Z metre tensors shaped `[B,D]` or `[B,D,Hs,Ws]`, optionally paired with a same-shaped Boolean mask. The actual candidate count can differ from the config at that stage. Later stages consume the selected stage's normal posterior state. Supplied tensors remain differentiable, and unsupported or masked slots receive no posterior mass.

```python
# batch contains calibrated RGB, intrinsics, poses and metre depth bounds.
axis_m = batch.bounds.new_tensor([[0.45, 0.52, 0.60, 0.65]])
prediction = model(batch, candidate_overrides={4: axis_m})
```

This is a fixed-input intervention on the native plane sweep. External author adapters and author checkpoint layouts keep their declared candidate schedules. Use the same model, input manifests, and evaluation protocol to measure the effect of an override. Validate slot ordering and feature grid shape first.

Use `python tools/prediction_delta.py baseline_maps changed_maps report.json` to compare same-manifest predictions before fusion. The report provides depth and confidence quantiles, threshold exceedances, confidence gate gains and losses and pixel locations of per-view maxima. Inspect paired 3D coverage with the [DTU protocol](FULL_SCENE_REPRODUCTION.md#dtu-point-cloud-evaluation) after independent fusion.
