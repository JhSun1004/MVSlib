# Model support

Levels describe a specific implementation and verified protocol.

| Level | Evidence |
|---|---|
| L0 | Publication indexed with provenance |
| L1 | Pinned author repository and executable integration or fixture-tested command |
| L2 | Independent reusable component implemented and verified |
| L3 | Complete network forward executed |
| L4 | Optimizer updates and checkpoint recovery executed |
| L5 | Author checkpoint loaded and numerical agreement checked against the pinned author graph |
| L6 | Formal Benchmark protocol reproduced and reported |

| Model and path | Level | Scope of verification |
|---|---:|---|
| Native MVSNet | L4 | CPU synthetic and real CUDA TRAIN forward, optimizer, resume and common fusion |
| Original TensorFlow MVSNet | L3 | Original DTU 3DCNN checkpoint on the pinned graph in TensorFlow v1 compatibility. One TRAIN reference produced depth and confidence. |
| Native CasMVSNet | L4 | CPU synthetic and real CUDA TRAIN forward, optimizer, resume and common fusion |
| CasMVSNet author compatibility | L5 | Released FPN checkpoint, all three stages checked against the pinned author code on synthetic input, real CUDA TRAIN forward |
| Native UCS-Net variant | L4 | U-Net encoder, detached posterior `±1.5σ` cascade, synthetic CPU and CUDA DTU TRAIN optimizer updates, resume and five-view fusion |
| UCS-Net author checkpoint integration | L3 | Pinned UCS-Net graph, strict original weights and historical PyTorch warp convention. Complete 49-view CUDA TRAIN prediction and common fusion. |
| PatchmatchNet author integration | L3 | Strict published checkpoint, synthetic forward and 49-view CUDA TRAIN inference, common fusion and separate original author-filter execution |
| GeoMVSNet author integration | L3 | Strict author checkpoint, 49-view CUDA TRAIN inference and fusion, single-view numerical sensitivity measured |
| MVSFormer++ author integration | L3 | Strict author weights, four-stage trace, 49-view CUDA TRAIN inference with both FlashAttention and SDPA and common fusion |
| Remaining [indexed methods](METHOD_MATRIX.md) | L0 | Survey and provenance |

No entry has reached L6. UCS-Net training uses a five-reference TRAIN subgraph. Author adapters also have complete 49-reference TRAIN scene diagnostics. Read the [controlled verification protocol](TRAIN_AUTHOR_VERIFICATION.md) for input normalization, fusion and precision controls. Official partitions, original full-view preprocessing, author-specific fusion and scoring retain their own gates. Native UCS uses the common masked geometry and positive candidate floor, with its own parameter topology and training weights.

## Runnable v0.3 paths

```bash
python -m mvslib demo runs/fixture
python tools/train.py --config configs/experiments/ucsnet_fixture.yaml \
  --scene runs/fixture --out runs/ucs-train
python tools/reconstruct.py --config configs/experiments/ucsnet_fixture.yaml \
  --scene runs/fixture --checkpoint runs/ucs-train/model.ckpt --out runs/ucs-recon
python tools/upstream_predict.py --model patchmatchnet --repo path/to/pinned/PatchmatchNet \
  --checkpoint weights/params_000007.ckpt --scene runs/fixture --out runs/patch-author
python tools/fuse.py --config runs/patch-author/config.json \
  --scene runs/fixture --predictions runs/patch-author --out runs/patch-fusion
```

GeoMVSNet uses the same adapter command with `--model geomvsnet`, a pinned checkout, and calibrated RGB dimensions divisible by 64. Select `--checkpoint` for a compatible author checkpoint or `--untrained-smoke` for a forward-only probe. Install dependencies of the pinned author model in its own environment. PatchmatchNet uses its original randomized proposal initialization, with an explicit CLI seed. Both adapters preserve the author forward, serialize camera-Z millimetres, and keep common fusion as a separate invocation.

Pinned sources and checkpoint evidence are recorded in the [method matrix](METHOD_MATRIX.md).
