# Protocol-resolved engineering benchmarks

Each row preserves the exact input and fusion scope. These scan17 measurements use
the seeded MVSlib DTU evaluator. A fixed-input run with the native fusion procedure
does not establish reproduction of a paper's full author protocol.

| Method | Protocol | Input W×H | References × sources | Points | Accuracy / Completeness / Overall (mm) | F@0.5 / 1 / 2 / 4 mm | Status |
|---|---|---|---|---:|---|---|---|
| COLMAP | Fixed input, native multiview fusion | 512×384 | 49 × 4 | 139,284 | 0.589119 / 0.946457 / 0.767788 | 27.20% / 74.33% / 95.76% / 99.22% | Independent score |
| COLMAP | Common input and fusion | 512×384 | 49 × 4 | 6,516,302 | 0.577198 / 0.399261 / 0.488229 | 70.30% / 89.53% / 97.36% / 99.42% | Independent score |
| COLMAP | Single-pixel diagnostic | 512×384 | 49 × 4 | 6,784,596 | 0.623610 / 0.381179 / 0.502394 | 69.72% / 88.97% / 96.90% / 99.27% | Independent score |
| CER-MVS | Common input and fusion | 512×384 | 49 × 4 | 5,589,814 | 2.307611 / 0.788669 / 1.548140 | 29.40% / 47.50% / 69.13% / 88.74% | Independent score |
| CER-MVS | Author-native dual scale | 1600×1200 + 3200×2400 | — × 10 | — | — | — | CPU input verified |

The three COLMAP rows share one geometric PatchMatch run. Their matching time
represents the same computation. Native fusion consumes sparse track co-visibility.
The single-pixel row diagnoses an empty sparse model and is excluded from method rankings.
Common fusion uses the calibrated four-source list, two votes, 6 mm and 1 px.
In the native CER-MVS row the two input sizes belong to two separate passes.

[JSON ledger with resources and fixed-query gains/losses](engineering_benchmarks.json)

[COLMAP Stereo Fusion 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/mvs/fusion.cc)
· [Known-camera FAQ](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses)
