# Source-resolved matching atlas

The atlas tracks the reference-conditioned feature path, the per-source match,
the support gate, and the first reduction over sources. Each record names the
author revision and source lines. Channel and group widths describe the
inspected author configuration. They can vary with the model configuration.

```text
images [B,V,3,H,W]
  └─ features [B,V,C,h,w] ── ref/source feature exchange, where used
      └─ candidate-conditioned match [B,S,G,D,h,w]
          ├─ physical source IDs [B,S] and support [B,S,D,h,w]
          ├─ optional source weight [B,S,h,w] or [B,S,D,h,w]
          └─ source reduction
              └─ fused cost [B,G,D,h,w] → spatial/depth regularization
CER: retain per-source depth pyramids → per-update [B,S,L(2r+1),h,w]
     → source reduction → correlation encoder → ConvGRU
IterMVS: per-scale source reduction → 10 fused match channels + depth → ConvGRU
```

| Method | Author feature width, coarse to fine | Source handling | First source reduction and cost consumer |
|---|---|---|---|
| MVSNet | 32 at stride 4 | Shared extractor, uniform variance | Streamed moments before TF channel-last 3D regularizer |
| CasMVSNet | 32/16/8 | Shared FPN, uniform variance | Stage moments before 3D CostRegNet |
| GeoMVSNet | 64/32/16/8 | Per-source group correlation, depth-axis softmax | Normalized sum over sources before geometry-aware 3D regularization |
| MVSFormer++ | 64/32/16/8, DINOv2-B width 768 | Reference-conditioned feature attention, entropy-based view weighting | Weighted cost mean, then Transformer/conv regularization |
| CER-MVS | 64, HR stride 4 | Per-source inverse-depth correlation pyramid, local lookup each iteration | Mean of ordered source lookups inside each updater, before ConvGRU |
| IterMVS | 48/32/16 | Initial learned source weights reused in multiscale matching | Per-scale weighted sum before CorrNet; GRU uses fused hypotheses |
| BridgeMVS | 64/32/16/8 | First-stage per-pixel source weights reused later | Weighted sum before bidirectional cost/mono fusion |
| MonoMVSNet | 64/32/16/8 | Reference mono features, optional CVPE, scalar or depth-dependent source weighting | Weighted cost reduction before the regularizer |
| GoMVS | 32/16/8 | Learned ordered visibility reused between stages | Scalar similarity mean before normal-guided 3D regularization |
| PatchmatchNet | 64/32/16 | Learned per-source pixel weight and local candidates | Weighted group scores before spatial SimilarityNet |
| TransMVSNet | 32/16/8 | Ref/source feature transformer, ordered source weights | Weighted scalar cost before 3D regularization |

In CER-MVS the recurrent feedback still affects each source lookup, because the
shared depth is used to query all retained source pyramids. The ConvGRU state
has already lost the source axis. In IterMVS, PatchmatchNet, GoMVS and BridgeMVS,
retaining ordered visibility scalars between updates or stages does not retain
the source-conditioned cost distributions. In GeoMVSNet and MonoMVSNet's
depth-dependent path, a source's depth softmax couples candidates but does not
create a direct source-to-source interaction. BridgeMVS exchanges information
between the monocular branch and the **aggregated** matching volume.

Raw matching work usually scales with the product of source count, channels,
depth samples and raster area. The retained tensors, operator workspaces,
feature backbones and precision determine peak memory. CER preserves the
source-by-depth pyramid; convolutional cascades usually stream source volumes
and keep the fused volume. Absolute model FLOPs are left missing until measured
for a pinned operator path. The catalog does not use matching-work asymptotics
to label whole-network FLOPs.

## CPU access

```python
from mvslib.source_atlas import read_source_capture, source_mechanisms

row = source_mechanisms("cer_mvs")
print(row["regularizer_input"], row["source_anchors"])

# An optional prior capture made by a pre-aggregation observer.
capture = read_source_capture("stage_01.npz")
matching, support = capture.for_source(physical_id=10, batch=0)
```

The capture declares its axis order with a scalar string field, either
`BSCDHW` for dense matching or `BSND` for sparse queries. It also supplies
`source_ids` with shape `[B,S]`, floating-point `evidence`, and boolean
`valid` with shape `[B,S,D,H,W]` or `[B,S,N,D]`. A missing pair must be
represented with an invalid mask; zero computed evidence can still be valid.
The reader never assigns source scores from a posterior or an aggregated volume.
For native adapters, see the existing
[stage contracts](../mvslib/neural/contracts.py) and
[sparse match interface](../mvslib/neural/research.py).

- [Machine-readable author links, source lines and cost paths](../mvslib/source_atlas.json)
- [CER-MVS paper](https://arxiv.org/abs/2205.04502) · [IterMVS paper](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.html)

## Compare aggregation order on the same evidence

Use one captured stage or one shared backbone for all arms. Keep the reference
and ordered physical source cameras, feature checkpoint, candidate depths,
warps, support mask, training split, losses and output grid fixed. A support
mask must be applied before any candidate competition or source normalization.
An all-invalid ray should produce the same missing output in every arm.

| Arm | Controlled change | Author paths that explain the distinction |
|---|---|---|
| Early reduction | Combine valid sources for each candidate before a shared depth mixer. | CasMVSNet reduces in the variance volume. IterMVS reduces source matching before its recurrent state, even though it reuses per-source weights. |
| Late reduction | Apply the same shared candidate mixer separately to each source, then apply the same masked source reducer. | CER-MVS retains per-source candidate pyramids up to the update block. Its recurrent hidden state receives the fused correlation channels. |
| Explicit candidate competition | Within each source, compute a candidate's contrast with the strongest valid alternative before reducing sources. Compare against the late arm with an equally budgeted candidate mixer. | A source depth softmax, such as GeoMVSNet's, already couples candidates. Test whether exposing an explicit contrast adds information at the point where the source axis is still available. |

Freeze the reducer and the output channel width separately from the mixer
placement. Check source-slot permutation with the same physical IDs and masks.
Only use depth or coverage labels for scoring after the outputs are frozen.
Report both parameter count and actual work, since a shared mixer over all
sources can keep the same number of weights while increasing MACs by a factor
of the source count. Include the masked operation count, peak allocated memory
and synchronized forward time. If one width cannot match both parameters and
work, report separate parameter-matched and work-matched controls.

A frozen capture supports numerical and mechanism checks. A short, matched
training run can test optimization. Measure the geometric claim using complete
refusion on the same fixed reference population and report both gains and losses.
A three-reference proxy and a fixed union of emitted points can reveal local
behavior and keep different score scopes from full reconstruction.

[BridgeMVS high source/candidate flow and observation points](BRIDGEMVS_MECHANISM.md)
