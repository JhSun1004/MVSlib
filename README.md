# MVSlib

MVSlib is a research framework for calibrated multi-view stereo. It provides a CPU reference reconstruction, a modular PyTorch stack, pinned author-model adapters, and a curated index of MVS papers and code. Its evaluation tools measure both geometric error and where a change recovers or loses coverage.

[中文文档](docs/README.zh.md) · [v0.2.0 release notes](docs/RELEASE_V02.md) · [Paper and code index](docs/PAPERS.md) · [Roadmap](docs/ROADMAP.md)

## Architecture

```mermaid
flowchart LR
    A["RGB, cameras, ordered views"] --> B["Features and depth hypotheses"]
    B --> C["Plane sweep and per-source evidence"]
    C --> D["Aggregation and regularization"]
    D --> E["Depth and confidence"]
    E --> F["Multi-view fusion"]
    F --> G["Point cloud and paired evaluation"]
    E --> H["Masked loss and checkpointed training"]
```

The [PyTorch guide](docs/PYTORCH.md) explains data contracts, model construction, experiment configuration and units. Author graph comparisons use their own pinned execution paths.

## Install and run a five-minute example

Use Python 3.10 or later. The CPU demo requires neither a dataset nor a checkpoint.

```bash
git clone --branch v0.2.0 https://github.com/JhSun1004/MVSlib.git
cd MVSlib
python -m pip install .
mvslib demo runs/fixture
mvslib run runs/fixture runs/cpu --reference runs/fixture/reference.npy
```

The demo writes a colored PLY and depth, confidence, and evaluation outputs. The generated scene contains two textured surfaces, an occlusion boundary and non-contiguous camera IDs.

For synthetic PyTorch training, install the optional extra and use the bundled experiment config.

```bash
python -m pip install '.[torch]'
mvslib-torch --threads 2 train --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/fixture --out runs/train
mvslib-torch --threads 2 reconstruct --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/fixture --checkpoint runs/train/model.ckpt --out runs/neural
```

![Depth and confidence from the synthetic Cascade component tutorial](docs/assets/synthetic-cascade-run.png)

*Shown above is the generated MVSlib fixture, a synthetic Cascade engineering example.*

<!-- algorithms:start -->
## Algorithms with Code

The released baseline is [v0.2.0](https://github.com/JhSun1004/MVSlib/releases/tag/v0.2.0).
Draft routes below use the development checkout. Author weight links are provisioning references.
The table follows the method-first navigation of [PFLlib](https://github.com/TsingZ0/PFLlib).

| Method | Venue | Paper | Author | Weights | MVSlib route | Train / predict | Config and evidence |
|---|---|---|---|---|---|---|---|
| MVSNet | ECCV 2018 | [MVSNet: Depth Inference for Unstructured Multi-view Stereo](https://openaccess.thecvf.com/content_ECCV_2018/papers/Yao_Yao_MVSNet_Depth_Inference_ECCV_2018_paper.pdf) | [code](https://github.com/YoYo000/MVSNet) | [author entry](https://github.com/YoYo000/MVSNet/blob/3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5/README.md) | [mvsnet](mvslib/neural/models.py) L4 (v0.2 L4)<br>[mvsnet_author](tools/mvsnet_tf.py) L3 (v0.2 L1) | mvsnet / mvsnet, mvsnet_author | [mvsnet config](configs/models/mvsnet.yaml), [evidence](docs/TRAIN_AUTHOR_VERIFICATION.md), [evidence](docs/V04_VERIFICATION.md) |
| CasMVSNet | CVPR 2020 | [Cascade Cost Volume for High-Resolution Multi-View Stereo and Stereo Matching](https://openaccess.thecvf.com/content_CVPR_2020/papers/Gu_Cascade_Cost_Volume_for_High-Resolution_Multi-View_Stereo_and_Stereo_Matching_CVPR_2020_paper.pdf) | [code](https://github.com/alibaba/cascade-stereo) | [author entry](https://github.com/alibaba/cascade-stereo/blob/2ae7da65515c82025383a0fbee8d6fe063dc7101/README.md) | [casmvsnet](mvslib/neural/models.py) L4 (v0.2 L4)<br>[casmvsnet_author](tools/author_scene.py) L5 (v0.2 L5) | casmvsnet / casmvsnet, casmvsnet_author | [casmvsnet config](configs/models/casmvsnet.yaml), [casmvsnet_author config](configs/models/casmvsnet_author.yaml), [evidence](docs/TRAIN_AUTHOR_VERIFICATION.md) |
| UCS-Net | CVPR 2020 | [Deep Stereo Using Adaptive Thin Volume Representation with Uncertainty Awareness](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cheng_Deep_Stereo_Using_Adaptive_Thin_Volume_Representation_With_Uncertainty_Awareness_CVPR_2020_paper.pdf) | [code](https://github.com/touristCheng/UCSNet) | [author entry](https://github.com/touristCheng/UCSNet/blob/a1361810f47b420941a1e7b32e24f37c305f0953/README.md) | [ucsnet](mvslib/neural/models.py) L4 (draft only)<br>[ucsnet_author](tools/upstream_predict.py) L3 (draft only) | ucsnet / ucsnet, ucsnet_author | [ucsnet config](configs/models/ucsnet.yaml), [evidence](docs/TRAIN_AUTHOR_VERIFICATION.md) |
| PatchmatchNet | CVPR 2021 | [PatchmatchNet: Learned Multi-View Patchmatch Stereo](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_PatchmatchNet_Learned_Multi-View_Patchmatch_Stereo_CVPR_2021_paper.pdf) | [code](https://github.com/FangjinhuaWang/PatchmatchNet) | [author entry](https://github.com/FangjinhuaWang/PatchmatchNet/blob/8dc6cb40bdb7053e856598b378425c76a9dcf5e0/README.md) | [patchmatchnet](tools/upstream_predict.py) L3 (draft only) | — / patchmatchnet | [evidence](docs/V04_VERIFICATION.md) |
| GeoMVSNet | CVPR 2023 | [GeoMVSNet: Learning Multi-View Stereo With Geometry Perception](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_GeoMVSNet_Learning_Multi-View_Stereo_With_Geometry_Perception_CVPR_2023_paper.pdf) | [code](https://github.com/doubleZ0108/GeoMVSNet) | [author entry](https://github.com/doubleZ0108/GeoMVSNet/blob/8ee8fd2cb06989f589e201cc9d15ad3189e4c563/README.md) | [geomvsnet](tools/upstream_predict.py) L3 (draft only) | — / geomvsnet | [evidence](docs/V04_VERIFICATION.md) |
| MVSFormer++ | ICLR 2024 | [MVSFormer++: Revealing the Devil in Transformer’s Details for Multi-View Stereo](https://openreview.net/forum?id=wXWfvSpYHh) | [code](https://github.com/maybeLx/MVSFormerPlusPlus) | [author entry](https://github.com/maybeLx/MVSFormerPlusPlus/blob/bdd980cfbae9a863b5489e2ed973612b192d11a5/README.md) | [mvsformerpp](tools/author_scene.py) L3 (v0.2 L3) | — / mvsformerpp | [evidence](docs/V04_VERIFICATION.md) |
| TransMVSNet | CVPR 2022 | [TransMVSNet: Global Context-aware Multi-view Stereo Network with Transformers](https://arxiv.org/abs/2111.14600) | [code](https://github.com/megvii-research/TransMVSNet) | [author entry](https://github.com/megvii-research/TransMVSNet/blob/16100feb97309a846f73af4be9ea4e2e833baf5d/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| MVSFormer | TMLR 2023 | [MVSFormer: Multi-View Stereo by Learning Robust Image Features and Temperature-based Depth](https://arxiv.org/abs/2208.02541) | [code](https://github.com/ewrfcas/MVSFormer) | [author entry](https://github.com/ewrfcas/MVSFormer/blob/4d7d46a4393d8dc6acabe4c87d2c80ef1184a05a/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| GoMVS | CVPR 2024 | [GoMVS: Geometrically Consistent Cost Aggregation for Multi-View Stereo](https://arxiv.org/abs/2404.07992) | [code](https://github.com/Wuuu3511/GoMVS) | [author entry](https://github.com/Wuuu3511/GoMVS/blob/3ff3c51603480247e39889496c6a2caaaa00fe95/README.md) | [gomvs](tools/upstream_predict.py) L3 (draft only) | — / gomvs | [evidence](docs/ALGORITHM_PLATFORM.md) |
| CasDiffMVS | IEEE TPAMI 2025 | [Lightweight and Accurate Multi-View Stereo With Confidence-Aware Diffusion Model](https://ieeexplore.ieee.org/abstract/document/11120351) | [code](https://github.com/cvg/diffmvs) | [author entry](https://github.com/cvg/diffmvs/blob/cd10d5c282a9cabd45a2f64598cd2b990b408d35/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| MVSAnywhere | CVPR 2025 | [MVSAnywhere: Zero-Shot Multi-View Stereo](https://arxiv.org/abs/2503.22430) | [code](https://github.com/nianticlabs/mvsanywhere) | [author entry](https://github.com/nianticlabs/mvsanywhere/blob/5bd49bba0992aa56060e1aa3bb40b2150b04726f/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| MonoMVSNet | ICCV 2025 | [MonoMVSNet: Monocular Priors Guided Multi-View Stereo Network](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_MonoMVSNet_Monocular_Priors_Guided_Multi-View_Stereo_Network_ICCV_2025_paper.pdf) | [code](https://github.com/JianfeiJ/MonoMVSNet) | [author entry](https://github.com/JianfeiJ/MonoMVSNet/blob/04858189f0f69b9299750a7c5d2fd168c64086e7/README.md) | [monomvsnet](tools/author_dtu_native.py) L1 (draft only) | — / — | [evidence](docs/EXTENDING_BENCHMARK.md) |
| MVSMamba | NeurIPS 2025 | [MVSMamba: Multi-View Stereo with State Space Model](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d55b8d2f6f6e6d130cbda350ff2a123c-Abstract-Conference.html) | [code](https://github.com/JianfeiJ/MVSMamba) | [author entry](https://github.com/JianfeiJ/MVSMamba/blob/8c981994e878a1dd2e27f09fada354c71e30e277/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| COLMAP | ECCV 2016 | [Pixelwise View Selection for Unstructured Multi-View Stereo](https://colmap.github.io/) | [code](https://github.com/colmap/colmap) | — | [colmap](tools/colmap_dense.py) L3 (draft only) | — / — | [evidence](docs/ENGINEERING_BENCHMARKS.md) |
| R-MVSNet | CVPR 2019 | [Recurrent MVSNet for High-resolution Multi-view Stereo Depth Inference](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yao_Recurrent_MVSNet_for_High-Resolution_Multi-View_Stereo_Depth_Inference_CVPR_2019_paper.pdf) | [code](https://github.com/YoYo000/MVSNet) | [author entry](https://github.com/YoYo000/MVSNet/blob/3ae2cb2b72c6df58ebcb321d7d243d4efd01fbc5/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| CVP-MVSNet | CVPR 2020 | [Cost Volume Pyramid Based Depth Inference for Multi-View Stereo](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yang_Cost_Volume_Pyramid_Based_Depth_Inference_for_Multi-View_Stereo_CVPR_2020_paper.pdf) | [code](https://github.com/JiayuYANG/CVP-MVSNet) | [author entry](https://github.com/JiayuYANG/CVP-MVSNet/blob/102766b2689b6ca83ec198dd8d5c5e9cf75e5903/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| BridgeMVS | arXiv preprint 2026 | [BridgeMVS: Bridging Multi-View Stereo and Monodepth via Bidirectional Dynamic Fusion](https://arxiv.org/abs/2611.30787) | [code](https://github.com/JianfeiJ/BridgeMVS) | [author entry](https://github.com/JianfeiJ/BridgeMVS/blob/623a9840489c8ea997b90839423537d9754f0beb/README.md) | [bridgemvs_low](tools/author_dtu_native.py) L1 (draft only)<br>[bridgemvs_high](tools/author_dtu_native.py) L1 (draft only) | — / — | [evidence](docs/EXTENDING_BENCHMARK.md) |
| S2S-MVS | NeurIPS (author release) 2026 | [Revisiting Multi-View Stereo: A Sequence-to-Sequence Formulation](https://arxiv.org/abs/2609.24850) | [code](https://github.com/AoxiangFan/S2S_MVS_release) | [author entry](https://github.com/AoxiangFan/S2S_MVS_release/blob/18ce6b90515774f5328ebccd5395a3e9fb8482b0/README.md) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| AA-RMVSNet | ICCV 2021 | [AA-RMVSNet: Adaptive Aggregation Recurrent Multi-view Stereo Network](https://openaccess.thecvf.com/content/ICCV2021/html/Wei_AA-RMVSNet_Adaptive_Aggregation_Recurrent_Multi-View_Stereo_Network_ICCV_2021_paper.html) | [code](https://github.com/QT-Zhu/AA-RMVSNet) | [author entry](https://github.com/QT-Zhu/AA-RMVSNet) | Indexed | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| GBi-Net | CVPR 2022 | [Generalized Binary Search Network for Highly-Efficient Multi-View Stereo](https://openaccess.thecvf.com/content/CVPR2022/html/Mi_Generalized_Binary_Search_Network_for_Highly-Efficient_Multi-View_Stereo_CVPR_2022_paper.html) | [code](https://github.com/MiZhenxing/GBi-Net) | [author entry](https://github.com/MiZhenxing/GBi-Net) | Indexed | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| NP-CVP-MVSNet | CVPR 2022 | [Non-Parametric Depth Distribution Modelling Based Depth Inference for Multi-View Stereo](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_Non-Parametric_Depth_Distribution_Modelling_Based_Depth_Inference_for_Multi-View_Stereo_CVPR_2022_paper.html) | [code](https://github.com/NVlabs/NP-CVP-MVSNet) | [author entry](https://github.com/NVlabs/NP-CVP-MVSNet) | Indexed | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| LG-MVSNet | arXiv preprint 2026 | [LG-MVSNet: Local Geometry-Guided Distribution Transport for Multi-View Stereo](https://arxiv.org/abs/2612.16250) | — | — | Indexed | — / — | [source and requirements](docs/METHOD_MATRIX.md) |
| CER-MVS | ECCV 2022 | [Multiview Stereo with Cascaded Epipolar RAFT](https://arxiv.org/abs/2205.04502) | [code](https://github.com/princeton-vl/CER-MVS) | [author entry](https://drive.google.com/file/d/1RPKn91dQgMt4_l1Q_SgzuEYjGmhrvwZb/view) | Source analysis | — / — | [source and requirements](docs/METHOD_MATRIX.md) |

[Support levels](docs/MODEL_SUPPORT.md) · [Benchmark matrix](docs/BENCHMARK_MATRIX.md) · [Method details](docs/METHOD_MATRIX.md) · [Machine-readable directory](mvslib/algorithms.json)
<!-- algorithms:end -->

## Reconstruct and compare

- [Real reconstruction example](docs/FULL_SCENE_REPRODUCTION.md) uses DTU TRAIN scan2, 49 calibrated references and an independent laser reference. It runs author-weight inference, colored PLY reconstruction and separate common and CasMVSNet author fusion. This is engineering acceptance on a TRAIN scene.
- [Module replacement tutorial](docs/COMPONENT_TUTORIAL.md) trains a custom 3D regularizer and scores a paired reconstruction. The [CPU module API](docs/MODULES.md) covers the reference pipeline.
- [Benchmark protocol](docs/FULL_SCENE_REPRODUCTION.md#dtu-point-cloud-evaluation) records accuracy, completeness, F-scores, fixed laser-query gains and losses, runtime and memory. Keep common fusion, author protocols and formal evaluation splits explicitly identified.
- [Three-grid DTU results](docs/results/dtu-common/README.md) report the full 512, 768 and 1024 comparison, with separate fusion gates and sealed score receipts.
- [ETH3D cross-scene development benchmark](docs/results/eth3d-cross-scene/README.md) reports CasMVSNet on courtyard and electro, six official local tolerances, and a CPU candidate geometry audit.
- [Papers and upstream sources](docs/PAPERS.md) organizes linked articles and implementations by research question.

For your own data, supply rectified RGB, a world-to-camera transform, pixel-grid intrinsics and an ordered pair file. Depth values express positive camera-Z. The [dataset and unit contract](docs/PYTORCH.md) explains conversion and input validation.

## Contribute and cite

Read the [contribution guide](CONTRIBUTING.md), [roadmap](docs/ROADMAP.md), and [third-party provenance audit](docs/THIRD_PARTY.md). Cite [MVSlib](CITATION.cff) and the original papers for each model used.

MVSlib project code covered by the maintainers' authorization uses [Apache-2.0](LICENSE). External sources, model checkpoints, and datasets retain their applicable terms.

## Development platform

[Unified CLI quickstart](docs/ALGORITHM_PLATFORM.md) · [Dataset support](docs/DATASET_MATRIX.md) ·
[Controlled DTU TRAIN verification](docs/TRAIN_AUTHOR_VERIFICATION.md) ·
[Research modules and plugins](docs/RESEARCH_FRAMEWORK.md).

[Integration and dataset quickstart](docs/EXTENDING_BENCHMARK.md) · [Real DTU scalar results](docs/results/dtu-common/README.md)

[Fixed cameras, sparse geometry and point-cloud evaluation](docs/EXTERNAL_INPUTS.md)
