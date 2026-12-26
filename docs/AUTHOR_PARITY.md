# Author semantics and checkpoint parity

MVSlib has two entry points for CasMVSNet. `casmvsnet` is the configurable native model. `casmvsnet_author` implements the pinned author FPN checkpoint graph. The graph requires three separate cost regularizers, no refinement head, complete views, image dimensions divisible by 32 and FP32. It retains millimetres inside the author sweep and converts the exported tensors to the common metric contract.

| Area | Native MVSNet | Native CasMVSNet | Pinned CasMVSNet checkpoint graph |
|---|---|---|---|
| Camera and warping | OpenCV camera-Z, integer-centered pixels, quarter-grid K and differentiable half-pixel grid normalization | Same geometry at each stride | Original relative projective matrices and zero-padded bilinear samples, including partial border samples. The normalized grid uses the historical `align_corners=True` convention. |
| Features | Compact CNN/BatchNorm. The official TensorFlow MVSNet uses a GroupNorm U-Net, a separate quarter-resolution feature stem, BGR preprocessing and per-image centering. | FPN with batched active-view features | FPN with original one-view-at-a-time calls and strict convolution/BatchNorm weight mapping. |
| Candidate axes | Uniform Z by default. Inverse depth is an opt-in registered sampler. | Global initial Z, then (D/2\) times the configured nominal interval on each side of the prior. Native maps resample on integer-stride anchors. | First stage uses the range endpoints. Later stages bilinearly resize the detached depth to full RGB, construct the local interval, then trilinearly resample to stage size. Both interpolations use `align_corners=False`. |
| Stage gradients | Single stage with gradients through depth warping | Fixed-interval sampler detaches depth; native adaptive ablation can propagate posterior gradients | Detaches prior depth between stages and author warp coordinates in the plane sweep. |
| Invalid slots | Exclude off-image and nonpositive projections; all-invalid rays export zero | Same mask at all stages and an explicit fallback for unsupported prior pixels | Author fixed-count population variance with zero-padded sample values; no visibility renormalization. Rejects unsupported input calibration and nonpositive candidate axes. |
| Regularization | Native 3D encoder-decoder with high-end padding; original TF graph wires downsampling from the raw volume and uses a different skip topology and logit sign | Three independent 3D encoder-decoders by default | Exact unshared 3D parameter mapping; each stage uses dimensions already divisible by eight. |
| Regression and confidence | Higher-is-better logits; soft expectation and four-bin posterior mass as native defaults | Same readout, with registered alternatives | Soft expectation in camera Z and four-bin mass starting one slot before the floored expected slot. |
| Depth supervision | Masked metric L1 | Weighted Smooth L1 with weights 0.5, 1, 2 and native 10 mm transition | For author-loss experiments use 1 mm Smooth L1 transition. MVSlib training also intersects explicit target/range validity. The parity check runs inference and does not compare training trajectories. |
| Reconstruction and scoring | Common reprojection voting, PLY and fixed-query nearest-neighbor diagnostics | Same common pipeline | Preserves author depth and confidence before common fusion. Official author fusion and scoring require separate protocols. |

## CasMVSNet checkpoint and numerical check

Use the [original checkpoint linked by the author](https://github.com/alibaba/cascade-stereo/blob/2ae7da65515c82025383a0fbee8d6fe063dc7101/CasMVSNet/README.md#testing-and-fusion).

```bash
python tools/import_author.py --config configs/models/casmvsnet_author.yaml \
  --checkpoint weights/casmvsnet.ckpt --out runs/cas-import
python tools/check_author_cascade.py path/to/cascade-stereo weights/casmvsnet.ckpt \
  --out runs/cas-parity.json
python tools/infer.py --config configs/models/casmvsnet_author.yaml \
  --checkpoint runs/cas-import/model.ckpt --scene data/calibrated-scene --out runs/cas-author
```

The published artifact uses an old binary format. The importer accepts its pinned SHA-256 via a data-only reader and maps every model tensor. For other modern checkpoints the importer uses PyTorch's weights-only reader and validates keys, shapes, types and finiteness. On the synthetic full-network comparison with the pinned author graph, maximum absolute depth difference across stages was 0.00049 mm, confidence difference was 0.0000072, and maximum logit difference was 0.00012. The verified author checkpoint also completed a real calibrated TRAIN scene forward.

## Original TensorFlow MVSNet

The TensorFlow variant has a different feature graph, normalization, 3D graph, weight layout and preprocessing from native MVSNet. The native model needs its own trained weights. The TensorFlow entry delegates checkpoint restoration to the pinned author graph using its original isolated environment. The author output stores depth, confidence, a scaled image and its matching camera. Use that camera for any depth fusion.

```bash
python tools/mvsnet_tf.py --plan --repo path/to/author-MVSNet --python path/to/tf1/python \
  --scene data/calibrated-jpg-scene --checkpoint-prefix weights/model.ckpt \
  --step 150000 --out runs/mvsnet-tf
```

Omit `--plan` to run in the explicitly provided author interpreter. The wrapper checks checkpoint shards and scene inputs and stages the images and cameras into an isolated run root before invoking `tf.train.Saver` through the author script. The original TensorFlow runtime and actual checkpoint execution remain pending on the tested platform. [Pinned author implementation](https://github.com/YoYo000/MVSNet/tree/3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5)
