# Controlled author-weight verification on DTU TRAIN

The controlled reconstruction uses TRAIN scan2 with 49 physical references, four ordered source views per reference, a 512×384 calibrated RGB grid and depth in millimetres. For the common-bounds arms, camera-Z bounds use 192 input slots and an interval scale of 1.06. Each author network still builds its own native per-stage hypotheses. MVSFormer++ applies its author RGB normalization. Fusion uses two consistent source votes, 1 px reprojection, 6 mm depth tolerance and zero minimum confidence. The independent DTU score uses the laser, observation mask and ground plane, with fixed reference-row coverage and a CasMVSNet common-fusion baseline. This is a single TRAIN scene engineering diagnostic.

## Precision and provenance

MVSFormer++ uses the same strict checkpoint, normalized RGB, per-stage projections, source order and author graph in two processes. The main comparison runs BF16 autocast with both TF32 switches disabled. Native FlashAttention uses the author extension. The SDPA adapter permits PyTorch automatic kernel dispatch. Record the actual operators with the probe below. Use single-reference controls to measure the effect of enabling TF32 and of disabling autocast separately. FP32 is a control on the SDPA path. The native extension arm uses a supported reduced precision.

On reference 18, the four-stage trace covers all per-view features, candidate axes, the cost tensor entering regularization, logits, probability, depth and confidence. Candidate order is the author model's native order. Trace files include hashes of normalized RGB and the per-stage projection matrices. Array traces can be large and should be collected only for selected references. The flash and SDPA arms export final depth and confidence for all 49 references before the same fusion.

| Ref. 18 absolute P99 | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|
| Features | 0 | 0 | 0 | 0 |
| Candidate axis, mm | 0 | 2.879 | 4.259 | 4.113 |
| Pre-regularization cost | 0 | 0.05017 | 0.01876 | 0.00911 |
| Logits | 0.06250 | 0.24219 | 0.75000 | 0.67969 |
| Probability | 0.00357 | 0.01851 | 0.05347 | 0.08633 |
| Depth, mm | 2.655 | 4.665 | 4.205 | 4.072 |
| Confidence | 0.01336 | 0.05557 | 0.09530 | 0.09894 |

P99 rounding can hide sparse differences. Across 49 views, the mean of view depth MAEs between the two backends was 0.221 mm, the largest view P99 was 6.513 mm and the largest pixel difference was 102.440 mm. On ref. 18, changing TF32 or AMP changed the output depth by 0.740 mm and 1.017 mm mean respectively. These are end-to-end changes, including later candidate ranges. On the same ref. 18 repeat, the maximum depth difference within a backend was 0.268 mm for native FlashAttention and 0.362 mm for SDPA. The profiled BF16 forward called the native extension six times and PyTorch flash SDPA twelve times on the native arm. The SDPA arm dispatched eighteen PyTorch flash SDPA calls. Within-backend variation and shared operators limit attribution to a single kernel.

| Upstream purpose | Pinned source and procedure |
|---|---|
| CasMVSNet author-compatible FPN | Use the Cas checkpoint path and the author parity recipe. Original normal filtering and independent common fusion have separate receipts. |
| PatchmatchNet | The MIT author graph uses seeded randomized proposal initialization, and its DTU script performs its own relative-depth and photometric filtering. |
| GeoMVSNet | The Apache-2.0 author graph retains geometry-aware feature fusion, inverse depth hypotheses, learned weighting, and frequency filtering. The author DTU pipeline has its own input scaling, depth interval, and filtering. |
| MVSFormer++ | The Apache-2.0 author DTU recipe uses its own resolution settings and Gipuma/Fusibile. Native FlashAttention on the common input validates the author graph and attention backend. The official DTU recipe is separately specified. |

The published code pins and license files are linked in the [method matrix](METHOD_MATRIX.md). Author weights are installed separately. Their hosting links and checksums identify source artifacts, with no redistribution grant implied. See the [FlashAttention source license](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/LICENSE) and [official release assets](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2) for the optional CUDA extension.

## Run the comparison

Set `$SCENE`, `$REPO`, `$WEIGHTS` and `$SHA256` to the calibrated scene, clean author checkout, full checkpoint and its SHA-256 digest. Use a CUDA environment with the matching official FlashAttention wheel for the native arm. Run each backend in its own Python process.

```bash
for backend in torch-sdpa flash-attn; do
  python tools/author_scene.py --model mvsformerpp --repo "$REPO" \
    --checkpoint "$WEIGHTS" --sha256 "$SHA256" --scene "$SCENE" \
    --out "runs/$backend" --attention-backend "$backend" --bf16 --former-tf32 off \
    --trace-refs 18 --trace-arrays
  python tools/probe_former_attention.py --repo "$REPO" --checkpoint "$WEIGHTS" \
    --sha256 "$SHA256" --scene "$SCENE" --ref 18 --backend "$backend" \
    --out "runs/$backend/dispatch.json"
done
python tools/compare_author_runs.py runs/torch-sdpa runs/flash-attn runs/attention-delta.json
```

To isolate a one-reference control, use `--only-refs 18 --trace-refs 18 --trace-arrays`, then pass `--allow-subset` to the comparison tool. In the PatchmatchNet and GeoMVSNet adapter, pass `--sources 4 --interval-scale 1.06` for the matching bounds. Use identical `fusion` settings when invoking `mvslib-torch fuse` and the same GT asset bundle and baseline in `mvslib-dtu`.

## Training acceptance and numeric limits

The native UCS-Net variant used 10 initial and 30 resumed optimizer steps on five real TRAIN references at 256×192, with no pretrained initialization. The mean training MAE over the first five steps was 60.617 mm and over the final five steps was 17.816 mm. Inference on the training references yielded 27.708 mm aligned depth MAE and 64,186 fused points. This establishes training and recovery. Generalization and original UCS-Net weight compatibility remain open.

GeoMVSNet reloaded the author DTU checkpoint with strict mapping. A single-reference comparison through the pinned author DataParallel graph showed zero P99 and a 27.327 mm maximum depth difference with the exact common input tensors. Independently repacking the physical cameras exposed sensitivity to approximately 0.000061 mm of translation rounding. This path remains L3 pending tighter error attribution and a broader numerical equivalence criterion. The controlled MVSFormer++ backend comparison also records a nonzero tail, so the integration remains L3 pending a numerical acceptance threshold and original-protocol comparison.
