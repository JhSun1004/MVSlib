# ETH3D courtyard development result

CasMVSNet reconstructed the public ETH3D high-resolution training scene
courtyard from 38 reference images and four ordered sources per reference.
The inputs use the existing calibrated camera graph, the 768×512 raster and
the pinned DTU author checkpoint. The camera centres and depth bounds
enter in metres and are converted to millimetres for prediction and
common fusion. The reconstruction is sealed before the official ETH3D
evaluator opens its independent laser scans. The evaluation cloud is
in metres. This is a local official-evaluator development result.

| Tolerance | Accuracy | Completeness | F1 |
|---:|---:|---:|---:|
| 1 cm | 87.8799% | 2.6583% | 5.1605% |
| 2 cm | 95.5271% | 6.1010% | 11.4695% |
| 5 cm | 98.7734% | 16.3445% | 28.0477% |
| 10 cm | 99.4844% | 26.1015% | 41.3533% |
| 20 cm | 99.6752% | 35.4771% | 52.3290% |
| 50 cm | 99.7694% | 45.5734% | 62.5670% |

The 2 cm score indicates high precision among reconstructed points and
low scene coverage. The 725,088-point result used the common filter with
two votes, a 6 mm depth tolerance, a 1 px reprojection gate and zero minimum
confidence. These inputs and fusion settings define the scope of the scores.

The initial CUDA FP32 path stopped after 22 completed views when
nonfinite values appeared before the second sweep at reference 22. The
same author graph and checkpoint passed on CPU at that reference. The
official result uses uniform CUDA ATen FP32 with cuDNN disabled. It
reuses two successful ATen control predictions and runs the remaining
36 views with the same backend. The partial first attempt is retained
outside the scored population.

Measured sum of model-forward intervals is 5.063 s. Fusion took 9.487 s
inside the runner and 12.55 s wall clock. Peak allocated GPU memory is
6.64 GiB and fusion peak host RSS is 907 MiB. All five leases are
released. Total GPU lease time is 50.339 s including the initial probe,
failed attempt and failure reproduction. Official scorer wall time was
not timed separately in this run.

[Reproduction commands](../../EXTENDING_BENCHMARK.md#courtyard-minimal-reproduction) ·
[Six official score rows](scores.csv) · [Sanitized receipt](receipt.json)
