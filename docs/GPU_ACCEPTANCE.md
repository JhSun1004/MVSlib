# GPU acceptance contract

Status is proposed for a later DAYAN ticket. The local CPU milestone includes no reservation or GPU result. A ticket must name one execution owner, resource and runtime allocation, permitted input manifests, output location, dependency hashes and fallback handling. DAYAN coordinates any Lab or DAYAN GPU request. Keep protected independent TEST and frozen Full-22 outside development and acceptance.

## Proposed budget and dependencies

- Start with one scheduler-allocated GPU and a two-hour maximum wall-time request, with a 24 GiB device as the planning target. Allocate one job at a time. Record GPU model/UUID, CUDA driver, CUDA runtime, Python and PyTorch builds. Record dependency versions and code commit. Verify CUDA allocation and a synchronized host/device tensor result first.
- Inputs are the generated five-view synthetic fixture and one explicitly approved and labeled public DTU **TRAIN** scan. Freeze camera IDs, source order, light indices, camera range convention, RGB dimensions, masks and checksums. Use the first two ordered sources during smoke tests, and state the separate author source budget in author comparisons.
- Start with each fixture config at its documented step count. Use a bounded crop or predefined resolution for the real TRAIN smoke run, with preflight size recorded. For author comparison use pinned CasMVSNet and MVSNet code plus lawful weights supplied under the artifact terms, in isolated environments. Keep all weight files and data on the compute device. Checkpoint conversion is out of scope for this gate.

## Acceptance stages

| Gate | Verification |
|---|---|
| Device preflight | Allocated UUID, isolated output directory, successful CUDA and synchronized tensor computation, clean start log. |
| Primitive parity | Report analytic and pinned author interior warp agreement with explicit matching corner conventions. Compare population variance and serial depth readout on matched inputs. Check finite gradients and invalid-pixel masks. Set FP32 max absolute error target of 1e-5 for the small bounded tensor fixture. |
| Synthetic train and resume | Run full loss/backward/optimizer for both networks with finite gradients and changed feature and regularizer weights. Record per-view cover and initial/final same-fixture MAE over the same references. Require at least a 30% reduction in mean step MAE over the final five vs initial five. Reload and continue from a checkpoint; verify an uninterrupted control within documented device repeatability. |
| CUDA AMP | Run a separate matched budget under CUDA FP16 autocast, keeping geometry and metrics FP32. Record loss scale/skipped updates, finite state, output masks and end-to-end convergence. Treat divergence or unexplained unsupported coverage as a failed run. |
| Real TRAIN smoke | Perform end-to-end backward and short overfit on the approved labeled samples, using the same views and labels for before/after checks. Export predictions for a complete authorized pair graph, validate image-grid calibration and point-cloud geometry, then run common fusion. Record all timings, allocated GPU memory, pixel coverage, MAE and cloud density. |
| Author comparison | Pin code, checkpoint, pre/post-processing and camera convention for every reference. First compare native and author runs on a shared tensor fixture. Keep author checkpoint evaluation and independently trained native method comparisons as distinct runs with their own protocol IDs. Report divergences and missing gates. |
| Evaluation | Freeze point queries, masks and thresholds ahead of scoring. Export depth MAE and coverage, accuracy, completeness, overall, precision/recall/F at 0.5, 1, 2, 4 mm, and paired gains/losses. Use engineering protocol labels for these TRAIN smoke tests. Official evaluation needs separate authorization, data and an agreed evaluator. |

Submit a single receipt with status, code SHA, hardware, input and artifact digests, commands, nonzero exit evidence, wall time, parameter counts, per-run peak VRAM, and prediction/fusion/evaluation report paths. Completion requires valid prediction and fusion artifacts for both model arms. A resumed attempt uses a new run directory and links the earlier failure. Keep views, scene membership and comparison settings fixed when optimizing memory.
