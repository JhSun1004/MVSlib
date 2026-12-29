# DTU common-protocol benchmark

The common track contains 25 real-scene reconstructions and 100 fixed-query
comparisons. The match uses 49 physical references and four ordered source
views at 512×384. Fusion uses two consistent views, a 1 px reprojection
threshold, a 6 mm depth tolerance and no extra confidence gate. The seeded
laser comparison uses independent scene references. The five scenes have
equal weight in macro scores. These are engineering scores across the
admitted TRAIN/DEV scenes.

| Method | Accuracy mm | Completeness mm | Overall mm | F@1 |
|---|---:|---:|---:|---:|
| CasMVSNet | 0.600063 | 0.327408 | 0.463736 | 0.916220 |
| UCS-Net | 0.605068 | 0.346070 | 0.475569 | 0.910893 |
| PatchmatchNet | 0.771254 | 0.427206 | 0.599230 | 0.844623 |
| GeoMVSNet | 1.056316 | 0.404517 | 0.730417 | 0.813413 |
| MVSFormer++ | 0.625082 | 0.298668 | 0.461875 | 0.897548 |

CasMVSNet anchors the fixed-query changes. Gains and losses count reference
points at each distance threshold. Projection figures and raw experiments
require locally authorized assets. See the commands and fusion gates in
[the benchmark protocol](../../BENCHMARK_COHORT.md).

| 768×576 comparison | 512 baseline | Fixed 1 px | Equivalent 1.5 px |
|---|---:|---:|---:|
| scan17 CasMVSNet | 0.454286 | 0.385904 | 0.427332 |
| scan17 GeoMVSNet | 0.783632 | 0.421193 | 0.470263 |
| scan17 MVSFormer++ | 0.448855 | 0.321724 | 0.344688 |
| scan28 CasMVSNet | 0.816466 | 0.736019 | 0.809792 |

Overall distances in millimetres. Each 768 arm uses the same prediction for
both fusion gates. Regenerate the raster directly from the original imagery.
Anchor the pixel-centre affine to the sealed 512 calibration, preserve
the source list, extrinsics and depth interval, then change only the
reprojection gate. The timing columns report inference and fusion intervals
recorded by the run. They exclude queue time. FLOPs and full end-to-end timing
are unmeasured for this archive.

[Eight-method intake matrix](coverage_matrix.csv) · [Scene CSV](per_scene.csv) · [JSON](scores.json) · [Macro CSV](macro.csv) ·
[LaTeX](macro.tex) · [Fixed queries](fixed_query.csv) · [Resolution CSV](resolution.csv)
