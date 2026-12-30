# ETH3D cross-scene development benchmark

Two public ETH3D high-resolution training scenes were reconstructed with the
same CasMVSNet author checkpoint, ATen FP32, a 768×512 working raster and four
ordered sources per reference. Courtyard has 38 references and electro has 45.
The prediction input and fusion use millimetres. The reconstruction submitted
to the official evaluator uses metres. All arms use the original scene
references at 1, 2, 5, 10, 20 and 50 cm.

| ID | Fusion policy |
| --- | --- |
| A | Two source votes, fixed 6 mm forward and reverse camera-Z tolerance and 1 px reprojection tolerance. Zero additional confidence gate. |
| B | Same common fusion with each directional tolerance set to `clip(0.0035233577297441488 × Z_mm, 6, 30) mm`. The courtyard coefficient came from matching a point count on courtyard without the laser reference. Electro uses that coefficient unchanged. |
| C | Pinned CasMVSNet normal filter with bilinear sampling, continuous source coordinates, strict 1 px and 1% reprojection tests, reference confidence > 0.9, and uniform averaging of accepted reprojected depths with the reference. The four-source adaptation requires two votes. The upstream CLI defaults to five votes. |

| Scene | Arm | Accuracy at 2 cm | Completeness at 2 cm | F1 at 2 cm |
| --- | --- | ---: | ---: | ---: |
| courtyard | A | 95.5271% | 6.1010% | 11.4695% |
| courtyard | B | 81.6278% | 20.9311% | 33.3187% |
| courtyard | C | 71.8624% | 25.5508% | 37.6980% |
| electro | A | 88.8625% | 2.5266% | 4.9134% |
| electro | B | 79.9621% | 7.6679% | 13.9939% |
| electro | C | 67.7440% | 17.8190% | 28.2162% |

Relative to A, the frozen ratio increased 2 cm F1 by 21.8492 percentage
points on courtyard and 9.0805 on electro. Accuracy decreased by 13.8993
and 8.9004 points, respectively. C makes several changes together and gives
a separate precision–coverage comparison. These scores describe two public
development scenes under the named protocols.

## Shared electro validity policy

`finite-positive-depth-shared-v1` preserves the raw finite predictions.
The valid raster is strictly `Z > 0`; nonfinite output stops processing.
A missing reference emits no point and a missing source contributes no vote.
In C, reject a source vote if any positive OpenCV bilinear weight touches a
missing or out-of-image pixel. Do not renormalize the remaining weights.
All 45 references use the same rule and the official evaluator keeps the same
reference population. There were 76,275 missing pixels over 13 references.
The author cascade retains finite signed intermediate candidates. This masked
protocol follows a prior stopped run that required every output pixel to be
positive.

## Candidate geometry audit

Run the CPU-only audit on the scene and complete prediction cache used for
the same CasMVSNet author run.

```bash
python tools/audit_cascade_geometry.py --scene "$CALIBRATED_SCENE" \
  --prediction "$FROZEN_CAS_PREDICTIONS" > candidate-geometry.json
```

The stage-2 bound subtracts the configured half-width from the minimum first
stage center. A positive bound rules out a zero crossing; a nonpositive one
identifies a potentially affected camera. The audit uses the default author
cascade policy (48/32/8 slots, local ratios 4/2/1, 192 base intervals as divisor)
and the recorded source order and camera hashes. It counts observed final
depths from the original cache. It compares projection displacement for
48 linear or inverse-depth samples with matched endpoints and 35 fixed rays
per image. Displacements are recorded in full-resolution source pixels
where both adjacent hypotheses project in front of and inside the source
camera. Physical near, middle and far thirds use the same depth interval
for both schedules. These are sampling diagnostics; the inverse grid has
no model accuracy claim.

The stage-2 bound was positive in all 38 courtyard and all six DTU
scene–resolution cells. It allowed crossing zero in 29/45 electro
references. Cached final nonpositive values occurred in 13 electro
references. The proof and the final counts answer different questions.
Stage posterior statistics require a stage trace.

[Six tolerances and point counts](official-scores.csv) ·
[Candidate geometry across eight cells](candidate-geometry.csv) ·
[DTU 512/768/1024 resolution comparison](../dtu-common/README.md) ·
[ETH3D evaluator](https://github.com/ETH3D/multi-view-evaluation)
