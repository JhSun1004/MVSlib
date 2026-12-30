# CER-MVS reproduction preflight

Multiview Stereo with Cascaded Epipolar RAFT, ECCV 2022. The inspected
author revision is 8062ddf6626a28b50ac7161a80d33ed10bbbbd43. The MIT
source license covers the code. The [author DTU checkpoint](https://drive.google.com/file/d/1RPKn91dQgMt4_l1Q_SgzuEYjGmhrvwZb/view)
was verified at 4,483,741 bytes and SHA-256
`b38b0cfdfd4a2d5aa3ab9bf4f319703ef51ada221e0b4ab8e2bcf2aff1576285`.
The full author RAFT model strictly loaded all 62 checkpoint tensors
(1,114,498 parameters) on CPU with exact readback. The original CUDA
correlation extension also built and imported in that process with CUDA
devices hidden. Checkpoint redistribution terms are unverified. [Author code](https://github.com/princeton-vl/CER-MVS/tree/8062ddf6626a28b50ac7161a80d33ed10bbbbd43)

## Keep the recurrent model intact

The reference context network produces the hidden state and context input.
The shared image encoder produces source and reference embeddings. The
alt_cuda_corr extension samples source embeddings along camera epipolar
trajectories indexed by reference inverse depth. The correlation pyramid
retains explicit source order, pools along the hypothesis axis, and queries
a local neighborhood at the current estimate on every iteration. Source
correlations are mean-aggregated by default. The ConvGRU updates its hidden
state and a stage-specific head predicts an additive inverse-depth residual.

The two default cascades run eight updates each. The first builds 64 slots
using spacing 0.0025/64; the second rebuilds a local window centered on the
detached prediction with spacing 0.0025/320 and 44 slots derived from its
three correlation pyramid levels and radius five. Inference exports a
camera-Z PFM by inverting the final disparity. The existing author output
does not supply a calibrated confidence map. Training supervises the
sequence with discounted loss and a scheduled depth/disparity mixture.
The cost pyramid can be instrumented at the source lookup before aggregation.
The loss, state update, disparity scaling and stage schedule should remain
inside the pinned author graph for the first reproduction.

## Validated inputs and execution gaps

We ran the author CPU DTU loader on an admitted scan17 reference. It read
one reference plus ten nominated sources on the original 1600×1200 image
raster. A second check used one reference plus four ordered sources on the
calibrated 512×384 raster. Both checks included their camera tensors; neither
produced depth predictions. An isolated compatibility alias for the legacy
NumPy scalar was used in the loader check. The official environment specifies
Python 3.7, PyTorch 1.7.1 and CUDA 11.0 with a compiled correlation extension.
The host-build receipt uses CPython 3.11.16, PyTorch 2.4.1+cu121,
NVCC 12.8.93, GCC 11.4, C++11 ABI false and an sm_89 target. The compiler
and embedded PyTorch CUDA versions differ by a minor release. The host
import validates linkage. Driver execution and numerical parity on the
target GPU are still pending.

Keep these receipts in separate experiment tracks:

- **Author-native route.** ECCV Table 1 specifies the 1600×1200 DTU raster,
  its doubled 3200×2400 pass, and ten sources in each. Freeze the author
  camera conventions at both scales before running. Multiresolution depth
  selection uses the high-resolution depth where it agrees within 2% of
  the resampled low-resolution depth. The author then adapts its
  reprojection and relative depth gates toward a scene coverage target
  using prediction consistency, followed by DTU MATLAB scoring. The
  original published split remains distinct from a scan17 development
  reconstruction.
- **Common route.** Explicit 512×384 RGB and K/T, four physical source
  IDs, one forward per reference at scale 1. Convert RGB once to the OpenCV
  BGR byte order used by the author loader, then use the author's input
  normalization. The HR encoder estimates
  inverse depth at stride four. Record the output grid and the author
  scale operation before promoting estimated Z to a common fusion grid.
  Preserve invalid depth and missing support, including nonpositive or
  nonfinite candidates. Use zero additional confidence gating and the
  separately declared common fusion/scorer, with no native multiresolution
  merge. An inference-grid round trip and a real learned-model forward are
  still required before scoring this adapted route.

For a one-reference run use a one-element PyTorch Subset of the full author
dataset. At this revision, the DTUTest length method returns the full
image-list length even if its internal subset list is shorter. Confirm the
output physical ID, strict checkpoint load, finite depth, effective source
count, two stage iteration counts, latency and peak memory. The upstream
demo recommends at least 24 GB GPU memory. No learned forward, fused cloud
or score is recorded. Use the [iteration receipt format](RESEARCH_FRAMEWORK.md#per-iteration-diagnostics)
for an optional trace.

[Paper](https://arxiv.org/abs/2205.04502) ·
[Author DTU config](https://github.com/princeton-vl/CER-MVS/blob/8062ddf6626a28b50ac7161a80d33ed10bbbbd43/configs/inference_DTU.gin) ·
[Author fusion source](https://github.com/princeton-vl/CER-MVS/blob/8062ddf6626a28b50ac7161a80d33ed10bbbbd43/fusion.py)
