# v0.4 verification scope

This stage builds on v0.3 draft model paths and candidate-axis diagnostics. The protected DTU evaluation partitions remain outside this engineering run. Camera and scene files used by the reported DTU TRAIN scan2 experiments remain in their authorized environment.

| Path | Evidence carried forward | New control | Remaining protocol gap |
|---|---|---|---|
| MVSNet author 3DCNN | Original checkpoint restored in TensorFlow v1 compatibility | 49 TRAIN references, author 128×96 camera grid export, common fusion and independent laser score | Original legacy CUDA environment and Fusibile author fusion |
| CasMVSNet | Native training/recovery, author checkpoint stage agreement and author normal fusion | Shared module contracts retain the native/author distinction | Additional author training and formal split evaluation |
| UCS-Net | Native training/recovery and complete author-weight TRAIN forward | Same input/score contract retained | Author training-state recovery and native Fusibile result |
| PatchmatchNet | Strict released weights and 49 references, four-source two-vote diagnostic | Ten-source graph with both common fusion and original five-vote filter | Full author input resolution, wider source graph and formal split |
| GeoMVSNet | Strict checkpoint and exact packed-camera single-reference numerical control | Deterministic 49-view prediction and the author's PCD alternative | Default Open3D CUDA fusion and official DTU split |
| MVSFormer++ | Strict weights, native FlashAttention and SDPA, causal candidate-state controls | Deterministic full-scene backbone comparison and paired fusion score | Original Gipuma/Fusibile and author training recovery |

## Fixed TRAIN comparisons

All arms below use the independent DTU laser evaluator. The `native filter` rows call the pinned external author code, with the indicated engineering scene graph. Results apply to this TRAIN scene.

| Arm | Fusion | Fused points | Overall (mm) | F@1 mm |
|---|---|---:|---:|---:|
| MVSNet 3DCNN, native 128×96 grid | Common, two votes | 372,708 | 0.575708 | 0.887602 |
| PatchmatchNet, ten sources | Common, two votes | 6,303,741 | 0.361634 | 0.952882 |
| PatchmatchNet, ten sources | Author filter, five votes | 5,573,989 | 0.330293 | 0.969874 |
| GeoMVSNet, deterministic, four sources | Common, two votes | 3,562,950 | 0.712492 | 0.863473 |
| GeoMVSNet, deterministic, four sources | Author PCD alternative, four votes | 337,348 | 1.123800 | 0.788350 |
| MVSFormer++ deterministic SDPA | Common | 6,069,912 | 0.310321 | 0.968412 |
| MVSFormer++ deterministic FlashAttention | Common | 6,069,824 | 0.310198 | 0.968404 |

- MVSNet retained the original output RGB images and quarter-grid intrinsics. Its 372,708-point result is a separate native-grid diagnostic. The CPU TensorFlow v1 compatibility path took 182.297 seconds for all 49 references.
- PatchmatchNet five-vote fusion gained 55 and lost 39,304 fixed queries at 1 mm versus common fusion on the same predictions. The overall F-score can rise while recall falls when precision changes.
- GeoMVSNet PCD retained far fewer points under the declared four-vote and 0.5 confidence recipe. It is an author-provided PCD alternative to the Open3D default.
- Deterministic MVSFormer++ compared 9,633,792 pixels. Cross-backend depth P95/P99/P99.9 was 0.966/3.158/9.743 mm; the maximum stayed at 101.422 mm. FlashAttention gained 305 and lost 324 laser queries at 1 mm versus SDPA.
- GeoMVSNet's full-scene default-to-deterministic comparison had zero P95, P99 of 3.507 mm and a maximum of 372.687 mm. At ref. 37 (y=16, x=32), the first-stage mode moved from 554.079 to 931.150 mm. The deterministic arm with cuDNN TF32 enabled exactly reproduced the frozen deterministic reference. Disabling cuDNN TF32 under deterministic execution returned that pixel to the 589.609 mm depth of the default run. The interaction is a single-reference control. It does not certify whole-scene equivalence under TF32 changes.

See [Research Framework](RESEARCH_FRAMEWORK.md) for compatibility, parameter matching and plugin loading. The bundled synthetic ablation uses 29,384 parameters per arm, with fixed inputs, seed, optimizer schedule and three controlled configurations.
