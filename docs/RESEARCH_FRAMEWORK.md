# Research framework and compatibility

The v0.4 development branch composes calibrated inputs, stage modules, fusion and offline evaluators. Existing author paths retain the author graph, precision choices and score conventions. The model support table records the evidence for each independently.

```mermaid
flowchart LR
  A["Calibrated MVSBatch"] --> F["Feature extractor"]
  A --> H["Depth hypotheses and validity"]
  F --> V["Cost-volume projection"]
  H --> V
  V --> M["Per-source matching"]
  M --> A2["View aggregator"]
  A2 --> R["Cost regularizer"]
  R --> D["Depth and confidence"]
  D --> H
  D --> U["Fusion"]
  U --> E["Manifest-based evaluator"]
```

| Extension | Registered kind | Main contract |
|---|---|---|
| Feature extractor | `feature` | Active RGB views in [0,1], with declared channels per integer stride |
| Hypothesis generator | `hypothesis` | Camera-Z metres, ascending valid slots, global or per-pixel axis and Boolean proposal validity |
| Cost-volume builder | `volume` | Calibrated features and metre depth via `VolumeInput`; source-ordered feature grids and Boolean projection support via `WarpedVolume` |
| Matching and view aggregation | `matching`, `aggregation` | Explicit evidence layout and output-channel declaration; incompatible layouts fail before a forward |
| Regularizer | `regularizer` | [B,C,D,h,w] and usable [B,D,h,w], returning higher-is-better logits |
| Depth and confidence | `regression`, `confidence` | Masked posterior and same-grid metre depth axis; dense output on the reference grid |
| Fusion | `fusion` | World coordinates in millimetres, RGB [0,1], explicit protocol ID |
| Benchmark evaluator | `evaluator` | Fixed cloud asset hashes, unit and world frame, shared reference queries and named result protocol |

In `MVSBatch`, world-to-camera transforms have translations in metres. Intrinsics refer to the integer-centred pixel grid. Built-in feature-grid intrinsics scale rows by inverse stride. Padded camera slots are excluded with explicit validity. The builder cannot reorder source slots. The engine combines builder support with candidate, reference-pixel and source-view validity. Matching and aggregation declarations specify representation as well as channel count. Arbitrary learned depths use `candidate_overrides` by feature stride and preserve differentiation through the native sweep.

## External plugins and controlled ablations

Install an authorized external package in the experiment interpreter and pass explicit `--plugin package.registration` before the installed CLI subcommand. The import executes trusted code in-process. Config files cannot import modules. The CLI records the registration module digest, also stored in training checkpoints and checked on inference and recovery. Pin the rest of the plugin environment separately. Keep private code, configs, and weights in the external package.

The repository provides a public module example. From the checkout:

```bash
python -m pip install '.[torch]'
python -m mvslib demo runs/train --seed 0
python -m mvslib demo runs/score --seed 9
PYTHONPATH=. python tools/ablate.py --matrix configs/ablations/module_contract_fixture.yaml \
  --plugin examples.public_plugin --train-scene runs/train --score-scene runs/score \
  --reference runs/score/reference.npy --out runs/module-fixture
```

Single-matching and multi-component arms share training and scoring data, seed, budget, and fixed reference queries. Optional `capacity` can explicitly select feature width, regularizer width or levels, and matching groups. `parameter_tolerance` is the allowed relative deviation from the named baseline; 0 requires exact equality before training. The report includes byte manifests, counts, absolute metrics and paired deltas. A capacity-matched comparison still changes the named capacity settings and should report them.

## Benchmark tracks

Use `mvslib-benchmark MANIFEST --out fresh-directory`. `common` requires equal fusion protocol labels and a shared hashed camera/input manifest, `author` retains separate author fusion declarations, and `official-receipt` maps pre-existing external evaluation receipts to the exact scored clouds. Official receipt collection records external evidence and the evaluator revision without sending a submission. Receipt labels require an evaluator revision and an explicit public evaluation role. `dtu-seeded` uses DTU reference laser, observation grid and ground plane in millimetres. `aligned` works on user-provided aligned clouds in mm, cm or m; report units are millimetres. Each role keeps its identity.

DTU, Tanks and Temples, ETH3D and calibrated industrial scenes use the same manifest interface. The reconstruction CLI expects a prepared calibrated scene with images, cameras and ordered pairs. Convert native formats separately and record camera convention, alignment, cropping, resolution and source selection. A private industrial scene is passed using local paths and the `calibrated` benchmark dataset identifier. The framework does not retrieve an external dataset or reuse a hidden evaluation split.

- [Tanks and Temples official data and alignment](https://www.tanksandtemples.org/download/)
- [ETH3D multi-view evaluation documentation](https://www.eth3d.net/documentation)
- [DTU reference evaluation and the existing author recipe](FULL_SCENE_REPRODUCTION.md#dtu-point-cloud-evaluation)

For a common manifest, set `camera_inputs` to a `{"path": ".../inputs.json", "sha256": "..."}` descriptor and record that same digest as `camera_inputs_sha256` in each arm. Record each cloud's own path and SHA-256 under `cloud`. The manifest also declares `role`, `track`, `dataset`, `scene`, `frame`, `unit`, `baseline`, and `evaluator` plus its asset arguments under `evaluation`. Each arm declares `frame`, `unit`, and `fusion_protocol`. The original `inputs.json` generated by inference supplies a content identity for the prepared cameras, images and pair file.

## Fixed-checkpoint interventions

Train a baseline separately and keep its checkpoint digest. Run the existing matrix without a training scene:

```bash
PYTHONPATH=. python tools/ablate.py --matrix configs/ablations/module_contract_fixture.yaml \
  --plugin examples.public_plugin --checkpoint "$BASELINE_CHECKPOINT" --sha256 "$BASELINE_SHA256" \
  --max-warp-cells 10000000 --score-scene runs/score --reference runs/score/reference.npy \
  --out runs/frozen-matrix --deterministic
```

All arms restore the base architecture and checkpoint strictly. Supported interventions are function-only hypothesis, volume, matching, aggregation, readout and confidence overrides on the native plane-sweep graph. Matching and aggregation must preserve the declared representation and all stage channels. The runner validates that the checkpoint state remains unchanged and checks the number of stage slots and ordered source-grid cells before and during inference. The cap is a nominal projection budget, so actual latency and peak memory remain separate measured outputs. Every arm uses the same seed and fusion, and labelled depth scoring is optional via `--depth-labels`. Use a matched-retraining matrix when studying learned feature, aggregation or regularizer changes.

## Private package lock

Use explicit `--plugin package.registration --plugin-lock /local/plugin-lock.json` on train, predict, ablation or benchmark. Schema 1 declares `modules`, keyed by selected registration module. Each value has a `root` relative to the lock file (or an absolute local root) and a `files` dictionary from relative filenames to SHA-256 digests. Include registration code, parent package initializers, and the local helper files that the experiment depends on. Verify dependencies and their versions separately.

The lock is checked before importing any selected source. Reports and checkpoints store the registration name, combined digest and file count. Keep the source tree, lock, weights and private run reports outside public commits. A registration module without a lock remains supported for existing public examples and records just its entry digest. The lock detects drift in declared files; a trusted plugin still runs in the current Python process.

See [Component adaptation boundaries](COMPONENT_ADAPTATION.md) for the source-level BridgeMVS, MonoMVSNet and GoMVS analysis.

See [External research integration](RESEARCH_INTEGRATION.md) for the pinned caller-facing contracts and runnable calibrated evidence example.

## Ordered coverage and recurrent cost receipts

Optional arm input profiles declare `raster_wh` and `source_views`. The
common track requires identical profiles when present, the same camera digest
and the same fusion identifier. Author variants can be reported in their
own protocols. Compare or rank variants only within a matching input and
fusion protocol, and keep official and engineering evaluation roles separate.

A query support receipt is a hashed JSON asset in the arm's `query_support`.
It must declare:

- `cloud_sha256`, `evaluation_assets` and `camera_inputs_sha256` matching the
  scored run. In the author track the camera digest is null in the evaluator
  receipt; record the actual input binding separately with the reconstruction.
- `query_population_sha256` for a frozen list of ordered query IDs, one
  positive `threshold_mm`, `support_mode` equal to `projected_ray` or
  `fused_point_provenance`, and the physical `reference_ids` in the order used
  to assess the coverage curve.
- A hashed `support` asset with a Boolean NPY of shape [reference, query].
  Each cell states whether that reference supports that query under the
  declared measurement. Deduplicate within a reference before export.

The benchmark emits a support-count histogram and an ordered prefix curve,
counting each newly covered query separately from an additional reference
that supports an already-covered query. Paired gains and losses use the
same ordered population and baseline, so an equal net cannot hide exchanged
surface regions. Projected rays are a geometry proxy. Fused provenance
requires actual per-reference lineage and cannot be recovered from an
unattributed PLY. These curves can audit saturation targets in experiments;
the evaluator does not create labels or add a training loss. They accompany
the original independent point-cloud metric rather than replacing it.

A resource receipt can add `recurrent` with `iterations_per_stage` and
`passes_per_reference` if each pass uses the same schedule. The evaluator
derives total recurrent updates per reference. For unequal schedules, use
separate pass receipts and keep the measured total time with the final
reconstruction. Optional `preprocess_s`, `evaluator_wall_s` and
`end_to_end_with_evaluation_s` must be measured in the actual run. The
last value covers input preparation through the completed evaluation.
Do not infer it by adding overlapping stage timings. Ordinary
`scene_wall_s` remains the reconstruction timer.

### Reference subsets and reference removal

For a new run, declare a top-level reference_scope with ordered
expected_reference_ids and observed_reference_ids. A proper subset is
labelled reference_subset_diagnostic. A complete roster is labelled
full_scene_evaluation. A subset cannot become an official scene receipt.
Keep diagnostic rows out of full-scene aggregates.

The prefix curve uses the declared observation order. The
fixed_union_removal field instead counts how many queries each
reference alone supports in the fixed set of contributions. It has no
access to the downstream fusion graph. Removing a reference can also
change which points other references emit through visibility, vote counts,
consistency or depth averaging.

To measure that effect, rerun fusion without the nominated reference while
holding all other inputs and the evaluator fixed. The optional
refusion_study descriptor within a query support receipt points to a
sealed JSON file. It repeats cloud_sha256, evaluation_assets,
query_population_sha256 and threshold_mm from the parent. Set
full_coverage to the Boolean NPY of final-cloud coverage over the same
ordered query population. Each item in reruns supplies removed_reference,
coverage (the new Boolean NPY) and a run_receipt asset. The receipt uses
mode "refusion", parent_cloud_sha256, fusion_protocol, the remaining
reference_ids in order and a hashed cloud descriptor. Also declare
removed_reference_as_source as excluded or retained and bind the ordered
fusion support graph under source_graph_sha256. Paths for the
rerun cloud are relative to its own receipt. Fixed-union loss and measured
re-fusion gains/losses are emitted in different fields. The Boolean coverage
for re-fusion is a result of scoring the final clouds on fixed queries;
it is separate from the per-reference projected support of the prefix curve.

### Per-iteration diagnostics

The optional RecurrentUpdateTrace observer for CER-MVS-style author update
blocks captures pre-update inverse depths, accepts the final scaled inverse
depth from the unchanged graph, and returns aligned camera-Z millimetre
states. Timings cover the update block rather than the preceding correlation
lookup or full scene. Host wall time, CUDA event duration and allocated bytes
before/after each update are labelled separately. Report full forward peak
memory and wall time alongside the trace. Use a dedicated traced receipt
because retaining tensors changes allocation and adds profiling overhead.

Save the initial state and each update as a NPY array of shape [steps+1,H,W].
The trace receipt binds states_sha256, grid_sha256 and consecutive
iterations telemetry. The offline tools/recurrent_depth_report.py command
accepts the trace and, optionally, a separately sealed labels NPY on the
same physical grid. Label receipts bind labels_sha256 and grid_sha256.
Each iteration reports the valid-to-missing changes, absolute depth update
on jointly valid rays, and the number corrected or originally correct and
lost on a fixed labelled population. Invalid output contributes to the
correctness transitions when a valid label exists. One-reference traces
are diagnostics. Run evaluation only after the prediction trace is sealed.
