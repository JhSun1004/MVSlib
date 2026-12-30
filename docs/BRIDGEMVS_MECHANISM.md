# BridgeMVS high · source and candidate flow

The author high DTU route uses a 1600×1152 image grid and five images with
the high checkpoint. It is a separate route from the low checkpoint used
with 1152×832. The description uses author revision
623a9840489c8ea997b90839423537d9754f0beb. Input-loader evidence and source
inspection are available for high. Resource readings and reconstruction
scores require execution of that checkpoint on the high route.

## What the prior contributes

- **Reference view only.** The frozen Depth Anything V2 backbone receives
  the reference, resized to patch-size multiples. A ViT-B patch size of 14
  turns the high input into a 1596×1148 encoder input, with a 114×82 grid
  of width-768 tokens. Intermediate tokens enter the DPT path as feature
  maps. Decoded monocular depth is a separate output.
- **Monocular features enter after source reduction.** The geometric FPN
  extracts reference and ordered source features. For each candidate depth
  the source feature is homography-warped and multiplied groupwise with the
  reference. A source-specific spatial weight is learned at stage one and
  upsampled for later stages. The weighted reduction produces
  B×G×D×H×W and removes the source axis. The DPT decoder features and this
  already-fused cost enter the per-stage regularizer together.
- **Geometry chooses the search windows.** Stage one samples the supplied
  inverse-depth range. Later stages use the previous multi-view posterior's
  winning depth and the derived inverse-depth interval. The decoded
  monocular depth is not used as a depth-hypothesis replacement in this
  author path.

[Author high route](https://github.com/JianfeiJ/BridgeMVS#dtu)
· [Encoder, costs and candidate schedule](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/models/bridgemvs.py#L141-L199)

## Where depth candidates interact

The per-stage cost first passes a spatial cost backbone. BDF down-projects
the aggregate with strided Conv3d, folding nearby depth slots into coarser
planes. Each such plane is then treated as a batch item by the dynamic
attention module. Its cost query and monocular key choose spatial
neighborhood weights for cost values. The reciprocal branch uses a
monocular query and a cost key for updating monocular values. The keys come
from the other branch and the values come from the same branch. The module
does not attend over physical source IDs.

A one-channel cost projection forms a softmax **over coarse depth planes**.
That distribution pools plane-specific monocular updates into 2D DPT
features and feeds the next stage. The cost residual is up-projected by
ConvTranspose3d. Full-depth logits go through a final softmax and discrete
winner selection. The source-weight predictor, BDF local attention
softmax, BDF coarse-depth softmax, and final depth softmax therefore answer
different questions. In particular, none of the BDF spatial attention
operators compares candidates across individual sources.

[Dynamic attention and residual](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/models/bdf.py#L235-L318)
· [Groupwise matching and final depth](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/models/bridgemvs.py#L214-L282)
· [Paper](https://arxiv.org/abs/2611.30787)

## Read-only observation and matched controls

Record the physical source IDs at the dataloader boundary. The homography
output and each grouped cost can be observed before summation. Stage-tag
the ordered visibility channels, fused volume, per-stage candidate grid,
post-BDF logits and the DPT feature passed forward. A source-resolved cost
capture needs to record the pre-reduction tensor and an explicit
projection-support mask. An aggregated posterior cannot supply those
channels.

For a research comparison, hold the same frozen monocular backbone,
cameras, source order, candidate grid, forward precision and masks for
early reduction and source-wise late processing. Measure the frozen mono
encoder, DPT/BDF stages, external source matching and final fusion
separately. An independently executed mono-only baseline or optional
extra DA2 branch adds encoder cost. It should have its own timing and
resource entry. Publish new geometric claims only with actual full-scene
refusion and independent scoring on the same query population.

[Source-resolved atlas and capture reader](SOURCE_MECHANISMS.md)
