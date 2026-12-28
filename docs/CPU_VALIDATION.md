# CPU validation

The initial development preview passed 24 tests on arm64 macOS, Python 3.12.15 and PyTorch 2.16.0 with two intra-op threads for the neural runs. The legacy CPU CLI generated 24,304 points from its original demo. Neural tests cover analytical warping, double-precision gradient checks, invalid support, padded view slots, variable candidates, module replacement, independent model registration, DTU file layout, actual optimizer updates, deterministic resume and point export.

## Synthetic two-plane scene

Use the [MVSNet fixture](../configs/experiments/mvsnet_fixture.yaml) and [CasMVSNet fixture](../configs/experiments/casmvsnet_fixture.yaml) with seed 123 on the seed-0 rendered scene. Each reference uses two sources in the existing pair order. Both model arms are trained and scored on the same scene. The fixture settings use different step budgets and small architectures. Results measure pipeline execution and overfit, with no generalization or architecture ranking claim.

| Model | Steps | Parameters | Initial → final step MAE, mm | Exported depth MAE, mm | Label coverage | Points |
|---|---:|---:|---:|---:|---:|---:|
| MVSNet | 120 | 29,384 | 38.65 → 4.46 | 5.22 | 89.32% | 21,639 |
| CasMVSNet | 50 | 67,952 | 40.28 → 6.86 | 9.83 | 92.27% | 21,880 |

Step MAE uses the first and last five updates. Exported depth MAE uses the coverage intersection of all five references. The following raw cloud diagnostics use the fixed 5,280 queries of the central camera surface. In the paired comparison CasMVSNet gained 146 and lost 2,887 of those reference queries at 2 mm compared with the MVSNet arm.

| Model | Accuracy, mm | Completeness, mm | Overall, mm | F@0.5 mm | F@1 mm | F@2 mm | F@4 mm | Five forwards, s | Fusion, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MVSNet | 3.56 | 3.81 | 3.68 | 43.25% | 62.08% | 74.39% | 81.30% | 0.018 | 0.006 |
| CasMVSNet | 8.55 | 6.38 | 7.46 | 3.83% | 7.53% | 14.99% | 35.45% | 0.063 | 0.006 |

## Pinned author primitive

From an author `alibaba/cascade-stereo` checkout containing commit `2ae7da65515c82025383a0fbee8d6fe063dc7101`, run `python tools/check_author_warp.py PATH_TO_AUTHOR_REPO`. The tool reads the pinned function and compares FP32 samples at 2,496 valid feature values on a synthetic per-pixel depth axis. With the author grid convention explicitly paired with `align_corners=True`, maximum absolute error was `1.92e-6`. Pairing the same author grid with `align_corners=False` gave `0.4852` maximum error. The difference identifies a porting risk when a dependency's default changes. The native sampler uses the corresponding grid formula for its explicit corner convention. [Pinned author warping code](https://github.com/alibaba/cascade-stereo/blob/2ae7da65515c82025383a0fbee8d6fe063dc7101/CasMVSNet/models/module.py#L293)

Real TRAIN scenes, full model numerical parity, author checkpoints, CUDA AMP and official benchmark scores require the subsequent acceptance runs.
