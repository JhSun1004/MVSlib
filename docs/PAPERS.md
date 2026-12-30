# Multi-view stereo reading index

Each question is a starting point for an experiment. The year is an indexing aid, including preprints. Links lead to external publications and implementations. Runtime evidence is generated from the algorithm directory.

[Rebuild the index](../tools/catalog.py) · [Machine-readable catalog](../mvslib/catalog.csv)

## Aggregation

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2026 | [LG-MVSNet](https://arxiv.org/abs/2612.16250) | — | When does transporting probability mass across pixels help? | Indexed |
| 2026 | [S2S-MVS](https://arxiv.org/abs/2609.24850) | [repo](https://github.com/AoxiangFan/S2S_MVS_release) | How can a sequence encode depth hypotheses? | Source analysis |
| 2024 | [GoMVS](https://arxiv.org/abs/2404.07992) | [repo](https://github.com/Wuuu3511/GoMVS) | How should oblique surfaces influence neighbor cost alignment? | Verified runtime |
| 2021 | [AA-RMVSNet](https://openaccess.thecvf.com/content/ICCV2021/html/Wei_AA-RMVSNet_Adaptive_Aggregation_Recurrent_Multi-View_Stereo_Network_ICCV_2021_paper.html) | [repo](https://github.com/QT-Zhu/AA-RMVSNet) | How can recurrent aggregation adapt to different views? | Indexed |
| 2018 | [MVSNet](https://openaccess.thecvf.com/content_ECCV_2018/papers/Yao_Yao_MVSNet_Depth_Inference_ECCV_2018_paper.pdf) | [repo](https://github.com/YoYo000/MVSNet) | How does a variance volume combine warped image features? | Verified runtime |

## Benchmark

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2022 | [RobustMVD](https://arxiv.org/abs/2209.06681) | [repo](https://github.com/lmb-freiburg/robustmvd) | Which datasets expose failures in cross-domain depth estimation? | Source analysis |

## Candidate

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2024 | [DS-PMNet](https://arxiv.org/abs/2312.15970) | [repo](https://github.com/Geo-Tell/DS-PMNet) | Can a learned sampler improve the PatchMatch proposals? | Indexed |
| 2023 | [DELS-MVS](https://openaccess.thecvf.com/content/WACV2023/papers/Sormann_DELS-MVS_Deep_Epipolar_Line_Search_for_Multi-View_Stereo_WACV_2023_paper.pdf) | — | How can a search move along an epipolar line? | Indexed |
| 2022 | [GBi-Net](https://openaccess.thecvf.com/content/CVPR2022/html/Mi_Generalized_Binary_Search_Network_for_Highly-Efficient_Multi-View_Stereo_CVPR_2022_paper.html) | [repo](https://github.com/MiZhenxing/GBi-Net) | Which interval should survive a binary refinement step? | Indexed |
| 2022 | [NP-CVP-MVSNet](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_Non-Parametric_Depth_Distribution_Modelling_Based_Depth_Inference_for_Multi-View_Stereo_CVPR_2022_paper.html) | [repo](https://github.com/NVlabs/NP-CVP-MVSNet) | Which depth modes should be carried to finer stages? | Indexed |
| 2021 | [PatchMatch-RL](https://openaccess.thecvf.com/content/ICCV2021/papers/Lee_PatchMatch-RL_Deep_MVS_With_Pixelwise_Depth_Normal_and_Visibility_ICCV_2021_paper.pdf) | [repo](https://github.com/leejaeyong7/patchmatch-rl) | Which depth proposals should a learned PatchMatch policy favor? | Indexed |
| 2021 | [PatchmatchNet](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_PatchmatchNet_Learned_Multi-View_Patchmatch_Stereo_CVPR_2021_paper.pdf) | [repo](https://github.com/FangjinhuaWang/PatchmatchNet) | How should propagation and evaluation share samples? | Verified runtime |
| 2020 | [CasMVSNet](https://openaccess.thecvf.com/content_CVPR_2020/papers/Gu_Cascade_Cost_Volume_for_High-Resolution_Multi-View_Stereo_and_Stereo_Matching_CVPR_2020_paper.pdf) | [repo](https://github.com/alibaba/cascade-stereo) | How much depth resolution should each cascade stage receive? | Verified runtime |
| 2020 | [CVP-MVSNet](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yang_Cost_Volume_Pyramid_Based_Depth_Inference_for_Multi-View_Stereo_CVPR_2020_paper.pdf) | [repo](https://github.com/JiayuYANG/CVP-MVSNet) | What search region is sufficient after a coarse prediction? | Source analysis |
| 2020 | [UCS-Net](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cheng_Deep_Stereo_Using_Adaptive_Thin_Volume_Representation_With_Uncertainty_Awareness_CVPR_2020_paper.pdf) | [repo](https://github.com/touristCheng/UCSNet) | How can a volume pyramid preserve depth detail? | Verified runtime |

## Dataset

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2020 | [BlendedMVS](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yao_BlendedMVS_A_Large-Scale_Dataset_for_Generalized_Multi-View_Stereo_Networks_CVPR_2020_paper.pdf) | [repo](https://github.com/YoYo000/BlendedMVS) | How should a dataset mix rendered content with captured imagery? | Indexed |

## Feature

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2026 | [BridgeMVS](https://arxiv.org/abs/2611.30787) | [repo](https://github.com/JianfeiJ/BridgeMVS) | How does monocular evidence change multi-view fusion? | Adapter route |
| 2024 | [FDN-MVS](https://link.springer.com/article/10.1007/s00371-024-03334-1) | [repo](https://github.com/ZYangChen/FDN-MVS) | How should feature distributions be normalized? | Indexed |
| 2023 | [MVSFormer](https://arxiv.org/abs/2208.02541) | [repo](https://github.com/ewrfcas/MVSFormer) | What do pretrained image features add to multi-view matching? | Source analysis |
| 2021 | [MVS2D](https://arxiv.org/abs/2104.13325) | [repo](https://github.com/zhenpeiyang/MVS2D) | How far can image-space processing replace volume operations? | Indexed |

## Generalization

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2025 | [MVSAnywhere](https://arxiv.org/abs/2503.22430) | [repo](https://github.com/nianticlabs/mvsanywhere) | How stable are zero-shot predictions across domains? | Source analysis |
| 2024 | [RobustMVS](https://ieeexplore.ieee.org/abstract/document/10528330) | [repo](https://github.com/ToughStoneX/Robust-MVS) | Can training on one domain generalize to others? | Indexed |

## Geometry

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2026 | [SPE-MVS](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_SPE-MVS_Spatial_Position_Encoding_Enhanced_Multi-View_Stereo_with_Monocular_Depth_CVPR_2026_paper.pdf) | — | How do monocular priors affect spatial position encoding? | Indexed |
| 2023 | [GeoMVSNet](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_GeoMVSNet_Learning_Multi-View_Stereo_With_Geometry_Perception_CVPR_2023_paper.pdf) | [repo](https://github.com/doubleZ0108/GeoMVSNet) | How can earlier geometry guide the next stage? | Verified runtime |
| 2022 | [CDS-MVSNet](https://openreview.net/pdf?id=_Wzj0J2xs2D) | [repo](https://github.com/TruongKhang/cds-mvsnet) | How can curvature change the sampling strategy? | Indexed |

## Interaction

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2025 | [ICG-MVSNet](https://arxiv.org/abs/2503.21525) | [repo](https://github.com/YuhsiHu/ICG-MVSNet) | Which features benefit from intra-view and cross-view context? | Indexed |
| 2024 | [EIA-MVS](https://ieeexplore.ieee.org/abstract/document/10700633) | [repo](https://github.com/bdwsq1996/EIA-MVS) | Where should features exchange information along an epipolar line? | Indexed |
| 2024 | [MVSFormer++](https://openreview.net/forum?id=wXWfvSpYHh) | [repo](https://github.com/maybeLx/MVSFormerPlusPlus) | Which feature and cost-volume interactions improve the cascade? | Verified runtime |
| 2023 | [ET-MVSNet](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_When_Epipolar_Constraint_Meets_Non-Local_Operators_in_Multi-View_Stereo_ICCV_2023_paper.pdf) | [repo](https://github.com/TQTQliu/ET-MVSNet) | How much context should epipolar attention gather? | Indexed |
| 2022 | [MVSTER](https://arxiv.org/abs/2204.07346) | [repo](https://github.com/JeffWang987/MVSTER) | Can epipolar interactions reduce the cost of cross-view matching? | Indexed |
| 2022 | [TransMVSNet](https://arxiv.org/abs/2111.14600) | [repo](https://github.com/megvii-research/TransMVSNet) | Can global context improve correspondence quality? | Source analysis |
| 2025 | [MonoMVSNet](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_MonoMVSNet_Monocular_Priors_Guided_Multi-View_Stereo_Network_ICCV_2025_paper.pdf) | [repo](https://github.com/JianfeiJ/MonoMVSNet) | Which source evidence benefits from reference-only monocular priors? | Adapter route |
| 2025 | [MVSMamba](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d55b8d2f6f6e6d130cbda350ff2a123c-Abstract-Conference.html) | [repo](https://github.com/JianfeiJ/MVSMamba) | How does the reference-centered scan strategy affect matching under view order changes? | Source analysis |

## Readout

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2023 | [DMVSNet](https://openaccess.thecvf.com/content/ICCV2023/papers/Ye_Constraining_Depth_Map_Geometry_for_Multi-View_Stereo_A_Dual-Depth_Approach_ICCV_2023_paper.pdf) | [repo](https://github.com/DIVE128/DMVSNet) | Can two depths represent discontinuities inside one cell? | Indexed |
| 2022 | [RayMVSNet](https://openaccess.thecvf.com/content/CVPR2022/papers/Xi_RayMVSNet_Learning_Ray-Based_1D_Implicit_Fields_for_Accurate_Multi-View_Stereo_CVPR_2022_paper.pdf) | [repo](https://github.com/Airobin329/RayMVSNet) | Can one-dimensional reasoning along a ray refine depth? | Indexed |
| 2022 | [UniMVSNet](https://arxiv.org/abs/2201.01501) | [repo](https://github.com/prstrive/UniMVSNet) | How should discrete bins represent continuous depth? | Indexed |

## Refinement

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2023 | [EPNet](https://ojs.aaai.org/index.php/AAAI/article/view/25330) | [repo](https://github.com/susuwj/EPNet) | What can preserve edges during depth refinement? | Indexed |
| 2023 | [NR-MVSNet](https://ieeexplore.ieee.org/abstract/document/10120723) | [repo](https://github.com/wdkyh/NR-MVSNet) | Which normal constraints help recover depth? | Indexed |
| 2022 | [CER-MVS](https://arxiv.org/abs/2205.04502) | [repo](https://github.com/princeton-vl/CER-MVS) | What information can a recurrent update reuse? | Source analysis |
| 2022 | [Effi-MVS](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Efficient_Multi-View_Stereo_by_Iterative_Dynamic_Cost_Volume_CVPR_2022_paper.pdf) | [repo](https://github.com/bdwsq1996/Effi-MVS) | How many depth update iterations are useful? | Indexed |
| 2022 | [IterMVS](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.pdf) | [repo](https://github.com/FangjinhuaWang/IterMVS) | Where can iterative probability estimation save memory? | Indexed |
| 2020 | [Fast-MVSNet](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Fast-MVSNet_Sparse-to-Dense_Multi-View_Stereo_With_Learned_Propagation_and_Gauss-Newton_Refinement_CVPR_2020_paper.pdf) | [repo](https://github.com/svip-lab/FastMVSNet) | How much dense inference can sparse measurements replace? | Indexed |
| 2019 | [Point-MVSNet](https://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Point-Based_Multi-View_Stereo_Network_ICCV_2019_paper.pdf) | [repo](https://github.com/callmeray/PointMVSNet) | When does point-space refinement help a coarse depth map? | Indexed |

## Regularization

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2023 | [CostFormer](https://arxiv.org/abs/2305.10320) | [repo](https://github.com/xmjtt/costformer) | Which cost cells should communicate through attention? | Indexed |
| 2019 | [R-MVSNet](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yao_Recurrent_MVSNet_for_High-Resolution_Multi-View_Stereo_Depth_Inference_CVPR_2019_paper.pdf) | [repo](https://github.com/YoYo000/MVSNet) | What can recurrence save when traversing depth planes? | Source analysis |
| 2025 | [CasDiffMVS](https://ieeexplore.ieee.org/abstract/document/11120351) | [repo](https://github.com/cvg/diffmvs) | How do uncertainty-guided diffusion updates compare under the same latency budget? | Source analysis |
| 2025 | [RRT-MVS](https://ojs.aaai.org/index.php/AAAI/article/view/32418) | [repo](https://github.com/JianfeiJ/RRT-MVS) | How does depth-slice recurrence change the trade-off between boundary detail and view consistency? | Source analysis |

## Temporal

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2021 | [DeepVideoMVS](https://openaccess.thecvf.com/content/CVPR2021/papers/Duzceker_DeepVideoMVS_Multi-View_Stereo_on_Video_With_Recurrent_Spatio-Temporal_Fusion_CVPR_2021_paper.pdf) | [repo](https://github.com/ardaduz/deep-video-mvs) | What should be retained across successive camera poses? | Indexed |

## Training

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2024 | [DIV-Loss](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08045.pdf) | [repo](https://github.com/alexrich021/div-loss) | How does the sampling scheme affect unsupervised learning? | Indexed |
| 2024 | [GC-MVSNet](https://openaccess.thecvf.com/content/WACV2024/papers/Vats_GC-MVSNet_Multi-View_Multi-Scale_Geometrically-Consistent_Multi-View_Stereo_WACV_2024_paper.pdf) | [repo](https://github.com/vkvats/GC-MVSNet) | What multi-scale consistency signals constrain the depth maps? | Indexed |
| 2023 | [CL-MVSNet](https://openaccess.thecvf.com/content/ICCV2023/papers/Xiong_CL-MVSNet_Unsupervised_Multi-View_Stereo_with_Dual-Level_Contrastive_Learning_ICCV_2023_paper.pdf) | [repo](https://github.com/KaiqiangXiong/CL-MVSNet) | Which contrastive relationships help without depth labels? | Indexed |
| 2022 | [DS-MVSNet](https://arxiv.org/abs/2208.06674) | [repo](https://github.com/wdkyh/DS-MVSNet) | Can synthesized depth supervise the matching volume? | Indexed |
| 2022 | [KD-MVS](https://arxiv.org/abs/2207.10425) | [repo](https://github.com/megvii-research/KD-MVS) | How does teacher guidance change multi-view supervision? | Indexed |
| 2022 | [RC-MVSNet](https://arxiv.org/abs/2203.03949) | [repo](https://github.com/Boese0601/RC-MVSNet) | What does rendering consistency contribute to training? | Indexed |
| 2021 | [U-MVS](https://openaccess.thecvf.com/content/ICCV2021/papers/Xu_Digging_Into_Uncertainty_in_Self-Supervised_Multi-View_Stereo_ICCV_2021_paper.pdf) | [repo](https://github.com/ToughStoneX/U-MVS) | Can uncertainty identify unreliable supervisory signals? | Indexed |

## Visibility

| Year | Paper | Code | Question | Status |
|---|---|---|---|---|
| 2025 | [ETV-MVS](https://www.sciopen.com/article/10.26599/BDMA.2024.9020075) | [repo](https://github.com/npucvr/ETV-MVS) | Which epipolar correspondences remain visible? | Indexed |
| 2020 | [Vis-MVSNet](https://www.bmvc2020-conference.com/assets/papers/0421.pdf) | [repo](https://github.com/jzhangbs/Vis-MVSNet) | How should occluded sources affect the aggregate? | Indexed |
