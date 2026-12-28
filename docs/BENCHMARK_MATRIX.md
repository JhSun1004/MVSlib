# Benchmark matrix

The first 20 targets are a roadmap to executable integrations. The training goal is at least eight verified paths. The status column reflects actual evidence.

| Method | Technical route | Status | External runtime | Verified MVSlib data |
|---|---|---|---|---|
| COLMAP | Classical PatchMatch with joint depth/normal and pixelwise view selection | Adapter route | External COLMAP binary and authorized dense backend | — |
| MVSNet | Single reference plane sweep with optional image-guided residual refinement | Verified runtime | PyTorch or original TensorFlow v1 graph / TF 2.15 compatibility | DTU TRAIN, Synthetic |
| R-MVSNet | Reference-depth recurrence over ordered hypotheses | Source analysis | Original author TensorFlow/CUDA and recurrent graph | — |
| CasMVSNet | Three coarse-to-fine reference cost volumes | Verified runtime | PyTorch; original FPN weights use the separate compatible graph | DTU TRAIN, Synthetic |
| UCS-Net | Uncertainty-aware adaptive thin cascade | Verified runtime | PyTorch; pinned author grid convention is retained | DTU TRAIN, Synthetic |
| CVP-MVSNet | Image pyramid with coarse absolute depth and fine residual search | Source analysis | Original PyTorch/CUDA environment; source license unresolved | — |
| PatchmatchNet | Learned iterative PatchMatch plus image-guided refinement | Verified runtime | PyTorch; preserve randomized proposal seed | DTU TRAIN |
| AA-RMVSNet | Recurrent depth sweep with adaptive intra-view and inter-view aggregation | Indexed | Author TensorFlow/CUDA environment needs clean validation | — |
| TransMVSNet | Context-aware cascade | Source analysis | Python 3.6–3.8, PyTorch 1.6–1.9, pytorch-fast-transformers | — |
| GBi-Net | Iterated generalized binary search over depth intervals | Indexed | Author PyTorch/CUDA; exact closure pending | — |
| NP-CVP-MVSNet | Sparse non-parametric distributions in a cost-volume pyramid | Indexed | Author PyTorch/CUDA, sparse cost aggregation dependencies | — |
| GeoMVSNet | Geometry-guided multistage reference estimation | Verified runtime | PyTorch; CUDA/cuDNN arithmetic settings are recorded | DTU TRAIN |
| MVSFormer | Transformer-enhanced cascade | Source analysis | Author PyTorch/CUDA presets and separate DINO/Twins assets | — |
| MVSFormer++ | Transformer-enhanced multistage reference depth | Verified runtime | PyTorch; author dependencies, DINO and attention backend | DTU TRAIN |
| GoMVS | Normal-guided cost aggregation in a reference cascade | Verified runtime | Author baseline Python 3.8, PyTorch 1.12, CUDA 11.6 | Synthetic (untrained) |
| CasDiffMVS | Confidence-aware diffusion refinement starting from a coarse depth | Source analysis | Author diffusion runtime; optional VGGT has a separate environment | — |
| MVSAnywhere | Reference-centric general-purpose zero-shot network with monocular and multiview pathways | Source analysis | Author PyTorch/CUDA demo runtime | — |
| MonoMVSNet | Monocular-prior-guided multistage MVS | Source analysis | Author PyTorch runtime; Depth Anything V2 and TEED assets | — |
| MVSMamba | State-space-enhanced cascaded MVS | Source analysis | PyTorch 1.13.1/cu117 author recipe and Mamba dependencies | — |
| BridgeMVS | Coupled multi-stage metric MVS and monodepth | Source analysis | Author requirements and separate Depth Anything V2 backbone | — |

The following ledgers use distinct protocols. An empty cell represents a missing result. Track C currently contains a single TRAIN scene engineering comparison. The MVSNet TensorFlow native-grid result uses a different image grid and remains in [verification notes](V04_VERIFICATION.md).

## A · Paper-reported scores

| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |
|---|---|---:|---:|---:|---:|---|
| COLMAP |  |  |  |  |  |  |
| MVSNet |  |  |  |  |  |  |
| R-MVSNet |  |  |  |  |  |  |
| CasMVSNet |  |  |  |  |  |  |
| UCS-Net |  |  |  |  |  |  |
| CVP-MVSNet |  |  |  |  |  |  |
| PatchmatchNet |  |  |  |  |  |  |
| AA-RMVSNet |  |  |  |  |  |  |
| TransMVSNet |  |  |  |  |  |  |
| GBi-Net |  |  |  |  |  |  |
| NP-CVP-MVSNet |  |  |  |  |  |  |
| GeoMVSNet |  |  |  |  |  |  |
| MVSFormer |  |  |  |  |  |  |
| MVSFormer++ |  |  |  |  |  |  |
| GoMVS | DTU · author-reported | 0.347 | 0.227 | 0.287 |  | [source](https://github.com/Wuuu3511/GoMVS/blob/3ff3c51603480247e39889496c6a2caaaa00fe95/README.md#section_dtu) |
| CasDiffMVS |  |  |  |  |  |  |
| MVSAnywhere |  |  |  |  |  |  |
| MonoMVSNet |  |  |  |  |  |  |
| MVSMamba |  |  |  |  |  |  |
| BridgeMVS |  |  |  |  |  |  |

## B · Verified author-configuration reproduction scores

| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |
|---|---|---:|---:|---:|---:|---|
| COLMAP |  |  |  |  |  |  |
| MVSNet |  |  |  |  |  |  |
| R-MVSNet |  |  |  |  |  |  |
| CasMVSNet |  |  |  |  |  |  |
| UCS-Net |  |  |  |  |  |  |
| CVP-MVSNet |  |  |  |  |  |  |
| PatchmatchNet |  |  |  |  |  |  |
| AA-RMVSNet |  |  |  |  |  |  |
| TransMVSNet |  |  |  |  |  |  |
| GBi-Net |  |  |  |  |  |  |
| NP-CVP-MVSNet |  |  |  |  |  |  |
| GeoMVSNet |  |  |  |  |  |  |
| MVSFormer |  |  |  |  |  |  |
| MVSFormer++ |  |  |  |  |  |  |
| GoMVS |  |  |  |  |  |  |
| CasDiffMVS |  |  |  |  |  |  |
| MVSAnywhere |  |  |  |  |  |  |
| MonoMVSNet |  |  |  |  |  |  |
| MVSMamba |  |  |  |  |  |  |
| BridgeMVS |  |  |  |  |  |  |

## C · Controlled common input and fusion scores

| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |
|---|---|---:|---:|---:|---:|---|
| COLMAP |  |  |  |  |  |  |
| MVSNet |  |  |  |  |  |  |
| R-MVSNet |  |  |  |  |  |  |
| CasMVSNet | DTU TRAIN scan2 · matched four-source graph, seeded laser | 0.329889 | 0.216833 | 0.273361 | 0.979162 @1 mm | [source](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| UCS-Net | DTU TRAIN scan2 · matched four-source graph, seeded laser | 0.336662 | 0.216159 | 0.276410 | 0.974826 @1 mm | [source](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| CVP-MVSNet |  |  |  |  |  |  |
| PatchmatchNet | DTU TRAIN scan2 · matched four-source graph, seeded laser | 0.457787 | 0.240753 | 0.349270 | 0.953004 @1 mm | [source](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| AA-RMVSNet |  |  |  |  |  |  |
| TransMVSNet |  |  |  |  |  |  |
| GBi-Net |  |  |  |  |  |  |
| NP-CVP-MVSNet |  |  |  |  |  |  |
| GeoMVSNet | DTU TRAIN scan2 · matched four-source graph, seeded laser | 1.128400 | 0.295854 | 0.712127 | 0.863576 @1 mm | [source](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| MVSFormer |  |  |  |  |  |  |
| MVSFormer++ | DTU TRAIN scan2 · matched four-source graph, seeded laser | 0.392501 | 0.227987 | 0.310244 | 0.968403 @1 mm | [source](../docs/TRAIN_AUTHOR_VERIFICATION.md) |
| GoMVS |  |  |  |  |  |  |
| CasDiffMVS |  |  |  |  |  |  |
| MVSAnywhere |  |  |  |  |  |  |
| MonoMVSNet |  |  |  |  |  |  |
| MVSMamba |  |  |  |  |  |  |
| BridgeMVS |  |  |  |  |  |  |

## D · Limited-view and industrial scores

| Method | Dataset and protocol | Accuracy | Completeness | Overall | F-score | Evidence |
|---|---|---:|---:|---:|---:|---|
| COLMAP |  |  |  |  |  |  |
| MVSNet |  |  |  |  |  |  |
| R-MVSNet |  |  |  |  |  |  |
| CasMVSNet |  |  |  |  |  |  |
| UCS-Net |  |  |  |  |  |  |
| CVP-MVSNet |  |  |  |  |  |  |
| PatchmatchNet |  |  |  |  |  |  |
| AA-RMVSNet |  |  |  |  |  |  |
| TransMVSNet |  |  |  |  |  |  |
| GBi-Net |  |  |  |  |  |  |
| NP-CVP-MVSNet |  |  |  |  |  |  |
| GeoMVSNet |  |  |  |  |  |  |
| MVSFormer |  |  |  |  |  |  |
| MVSFormer++ |  |  |  |  |  |  |
| GoMVS |  |  |  |  |  |  |
| CasDiffMVS |  |  |  |  |  |  |
| MVSAnywhere |  |  |  |  |  |  |
| MonoMVSNet |  |  |  |  |  |  |
| MVSMamba |  |  |  |  |  |  |
| BridgeMVS |  |  |  |  |  |  |
