# v0.3 and v0.4 reproducibility matrix

The tested revisions and experiments below are separate identities. Both
candidate wheels use development version metadata. Select artifacts by
commit and SHA-256, even when the wheel filenames match.

| Evidence | Code revision | Base tests | PyTorch tests | Identity |
|---|---|---:|---:|---|
| v0.2.0 stable | [22e04d6](https://github.com/JhSun1004/MVSlib/commit/22e04d68f684c728677292f09423fb0a600e8a5e) | See release | See release | [v0.2.0 release](https://github.com/JhSun1004/MVSlib/releases/tag/v0.2.0) |
| v0.3 candidate, central and dedicated thread | [e369530](https://github.com/JhSun1004/MVSlib/commit/e369530d0911ef829a5545cc15b2237c17f990cf) | 17, 1 skipped | 34 passed | [PR #3](https://github.com/JhSun1004/MVSlib/pull/3) |
| v0.4 initial candidate, central and dedicated thread | [7cf2c5b](https://github.com/JhSun1004/MVSlib/commit/7cf2c5b988f8fbc44f9d4f9dc7eee0775c1dea65) | 22, 1 skipped | 42 passed | Initial v0.4 wheel |
| v0.4 follow-up candidate, dedicated thread | [e6ac36c](https://github.com/JhSun1004/MVSlib/commit/e6ac36c34e120e667ca5daa00f720c48324771b8) | 23, 2 skipped | 44 passed | [PR #6](https://github.com/JhSun1004/MVSlib/pull/6) |

The two added PyTorch tests cover stable candidate ties and missing slots,
and calibrated per-source residuals including gradients and ID validation.
CPU-only discovery skips the new PyTorch module as one entry. The central
synthetic 2×2 used a separate local patch over the initial wheel. The
dedicated follow-up uses the committed factorial manifest implementation.

## MVSFormer++ comparison identities

All rows use DTU TRAIN scan2, the author checkpoint with SHA-256
`a3779f6831340242b99a0cc64b57e5a3510a27034bbd3129553e940d8726e207`,
BF16, TF32 off, and deterministic PyTorch algorithms. The author tree is
pinned in the [source audit](THIRD_PARTY.md).

| Run | MVSlib source | Population | Meaning |
|---|---|---|---|
| Historical FlashAttention and SDPA auto | `fe3452a7` | 49 references | Original full-track fusion. Common Overall 0.310198 and 0.310321 mm |
| FlashAttention versus forced math SDPA, first control | `61ce8836` | Ref11, 196,608 pixels | Depth P99/P99.9/max 5.408/20.986/109.993 mm. Stage probes apply to this reference |
| FlashAttention versus forced math SDPA, extension | Reused FlashAttention from `fe3452a7`, math SDPA from `61ce8836` | 49 references, 9,633,792 pixels | Depth P99/P99.9/max 4.227/12.983/109.993 mm. Common Overall 0.310198 and 0.310324 mm |

The maximum remains at ref11, pixel (y=60, x=32). The distribution changes
when all references enter the denominator. The scoped single-reference
FlashAttention repeat agrees with the corresponding full-run output.
Only the substituted attention calls are forced to the math kernel. The
full-scene point clouds use the shared fusion protocol with 2 source votes,
1 px, 6 mm and minimum confidence 0, followed by seeded Python DTU TRAIN
evaluation. The result supports an engineering comparison on that scene.

## Frozen-checkpoint MVSNet identities

The original three arms and the two missing factorial cells use the
`a5f248ca` CPU runner, DTU TRAIN scan2's five references, 2 sources,
12 candidates, seed 123, 29,384 parameters and 368,640 nominal warp cells
per arm. The checkpoint came from the uniform-axis 80-step run, SHA-256
`50d1005911fbb42c9c25a8fa8ec4963328a2bea836c7937f5167541a2237b42a`.
The common fusion uses 1 vote, 1 px, 12 mm and minimum confidence 0. Point
metrics use the raw aligned laser reference. The units are millimetres.

| Arm | Report identity | Depth MAE | Raw Overall |
|---|---|---:|---:|
| Uniform + soft argmin | Original baseline, reused as 00 | 14.641 | 12.828 |
| Uniform + local peak | Original readout, reused as 01 | 18.319 | 12.827 |
| Inverse + soft argmin | New independent axis control, 10 | 32.403 | 23.167 |
| Inverse + local peak | New factorial cell, 11 | 35.115 | 20.854 |
| Inverse + local peak + entropy confidence | Original combined, retained as confidence control | 35.115 | 20.854 |

Cell 11 and the original combined arm have equal depth maps and identical
fused-cloud SHA-256 at minimum confidence 0. Their confidence maps differ.
The axis intervention accounts for the larger conditional MAE increase in
this frozen setup. The observed results cover direct replacement. Short
adaptation and matched retraining remain separate experiment identities.

When a new interface request arrives, record the pinned source, module or
plugin identity, ordered inputs, operator settings, budget and scoring protocol.
For calls and payload contracts, see [External research integration](RESEARCH_INTEGRATION.md).
