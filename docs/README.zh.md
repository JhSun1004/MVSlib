# MVSlib 中文快速上手

这个仓库把多视图立体研究分成三层。先按[研究问题选论文](PAPERS.md)，再从[模块接口](MODULES.md)选择要替换的环节，最后对同一组参考点计算三维覆盖增损。[外部模型接入](ADAPTERS.md)说明如何复用已生成的深度图。

公开开发集结果见 [ETH3D courtyard 与 electro 三臂评价](results/eth3d-cross-scene/README.md) 和 [DTU 三档分辨率对照](results/dtu-common/README.md)。两者各保留原始评分协议。

## 第一次运行

需要 Python 3.10 或更高版本。在项目根目录执行以下命令。

~~~bash
python -m pip install -e .
python -m mvslib demo runs/example
python -m mvslib compare runs/example runs/ablation configs/base.json configs/peak.json configs/robust.json configs/inverse.json --reference runs/example/reference.npy
~~~

打开 runs/ablation/paired.csv 比较结果。每个子目录都有彩色点云 cloud.ply、逐视深度及置信度、输入摘要和 run.json。每次指定新的输出路径即可保留旧结果。

示例中有五个物理相机、遮挡边缘和两层带纹理的平面。线性深度网格正好包含两层真值，因此对线性采样特别有利。这里的分数只用来验证计算流程。真实数据请单独登记场景、相机、单位、模型、融合器和评分协议。

## 替换一个模块

对照 configs/base.json，单独修改一个字段即可建立对应对照。例如只把 aggregate 从 mean 改成 best_k，就能比较保留全部有效来源与保留最低代价的若干来源。用 python -m mvslib modules 查看全部已注册项。用 python -m mvslib papers candidate 查找候选深度相关工作。

自定义输入采用 MVSNet 的 images、cams 和 pair.txt 结构，使用已去畸变的 RGB、世界到相机外参、像素内参和毫米制相机深度。更换场景时需要调整 near、far、sources 和 votes。输出的 Overall 是双向最近邻距离均值，不包含官方 DTU 掩膜和降采样。

内置 fit 仅用深度标签拟合一个温度参数。CasMVSNet、MVSFormer++ 和可选 GMCE 的调用器需另备本地模型环境，默认只打印执行计划。公开库不含第三方源码、权重和研究数据。当前收录、接口适配和完整复现分开记录。

## PyTorch v0.2 开发预览

当前阶段使用本地 CPU 合成场景验证。MVSNet 已实现共享特征、可微平面扫描、方差代价体、三维正则、概率读出、监督训练和融合。CasMVSNet 已实现三级 FPN、围绕上一阶段深度的局部候选、逐级三维正则和监督。两者已执行反向传播、优化器更新、checkpoint 加载、深度导出及融合。MVSFormer++ 有旧版命令与导出格式适配，UCS-Net、PatchmatchNet 已收录作者实现。作者整网复现、真实 DTU 数据验收、CUDA 和正式评价均待执行。

```bash
python -m pip install -e '.[torch]'
python -m mvslib demo runs/torch-fixture
python tools/train.py --threads 2 --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/torch-fixture --out runs/mvsnet-train
python tools/reconstruct.py --threads 2 --config configs/experiments/mvsnet_fixture.yaml \
  --scene runs/torch-fixture --checkpoint runs/mvsnet-train/model.ckpt --out runs/mvsnet-recon
python tools/evaluate.py --cloud runs/mvsnet-recon/fusion/cloud.ply \
  --reference runs/torch-fixture/reference.npy
```

切换为 `configs/experiments/casmvsnet_fixture.yaml` 并使用新的运行目录可执行三级级联。训练支持配置继承、种子、checkpoint 续训、逐步日志和输入哈希。推理、融合、训练和评价都有单独入口。使用 `tools/benchmark.py --help` 查看共同数据及共同融合下的双模型比较。推理与融合输出深度 NPZ 和点云 PLY。

### 数据与接口

- 参考相机占第 0 槽，来源相机按 pair 文件顺序排列。物理相机 ID 可不连续。批内可用布尔掩码表示不同视图数量。每批图像使用同一空间尺寸。
- 神经网络内部使用米、正相机 Z 和 world-to-camera 变换。整数坐标是像素中心。特征金字塔按步长缩放内参。Warping 的 `align_corners=False` 与半像素归一化配套。投影无效的位置没有源视图支持。
- 候选轴支持全图与逐像素候选，始终按相机 Z 升序，包含均匀、逆深度、固定间隔级联和不确定性采样。模型可输出候选有效性、逐源证据、原始 logits、概率体、连续深度和置信度。投影和概率运算在混合精度训练中使用 FP32。
- 在可信的 Python 插件中注册组件，再通过配置选择。完整模型也可以独立注册并返回预测。源视图顺序、网络状态、相机语义、损失和输出定义属于方法复现协议。
- `data.dataset: dtu` 读取按扫描组织的预处理 DTU 推理目录。`dtu_train` 读取含 `Cameras`、`Rectified` 和 `Depths_raw` 的预处理训练根目录，需显式列出 TRAIN 扫描和可选光照。自定义 RGB 场景可提供对齐的 NPY/PFM 深度与可选布尔掩码。
- 参考 RGB 网格上的深度和置信度可独立导出，公共融合在毫米单位下执行双向几何验证。诊断支持深度 MAE 和覆盖率、点云 accuracy/completeness/overall、precision/recall/F，以及相同参考查询的增益和损失。正式 DTU 评价和 RobustMVD 评价使用各自冻结的输入与官方评分流程。

[架构图和完整张量协议](PYTORCH.md) · [逐方法模块矩阵](METHOD_MATRIX.md) · [仓库审计与许可证选项](REPOSITORY_AUDIT.md) · [真实 GPU 验收合同](GPU_ACCEPTANCE.md)

## 作者权重、消融与训练记录

CasMVSNet 的 `casmvsnet_author` 使用独立兼容路径，保留作者零填充、候选轴及三阶段权重。可执行的权重转换与逐级对照见[作者语义审计](AUTHOR_PARITY.md)。原版 MVSNet 的 TensorFlow 恢复入口需安装作者环境。现有原生 MVSNet 以自己的 checkpoint 训练和推理。

`tools/ablate.py` 读取统一 YAML 矩阵，对 FPN 方差、组相关、均匀候选、不确定候选、三槽／五槽局部读出及两种置信度配置分别重新训练。使用同一评分场景、参考查询和融合参数输出绝对结果与配对差值。合成示例在 [README](../README.md#author-checkpoints-and-controlled-experiments)。训练输出 `steps.jsonl`，安装 `.[torch,logging]` 后可用 `--tensorboard`。

## 完整场景复现与自定义组件

[完整场景运行文档](FULL_SCENE_REPRODUCTION.md)包含固定作者版本、严格导入作者权重、同输入对照、阶段张量记录、彩色融合与独立激光 DTU 评价命令。训练场景结果单列为 TRAIN 工程复核。三维评分输入包含观察掩码和地平面，逐阈值输出固定查询增益和损失。

[自定义代价正则教程](COMPONENT_TUTORIAL.md)可直接执行训练、重建和评分，说明深度候选、匹配、聚合、正则和读出替换后何时需重训。

## v0.3 模型覆盖

原生 UCS-Net 变体在 DTU TRAIN 小场景完成训练、恢复和预测。PatchmatchNet 与 GeoMVSNet 使用作者权重执行 49 视图推理。MVSFormer++ 在同一场景完成 FlashAttention 与 SDPA 的逐阶段对照和统一融合。按实现路径和证据查看 [L0–L6 模型矩阵与运行示例](MODEL_SUPPORT.md)。

## v0.2 候选版

[发布、安装及升级说明](RELEASE_CANDIDATE_V02.md)列出支持等级、已知限制和 wheel 安装方式。基础安装支持 CPU 重建和独立 DTU 点云评价。需要训练时安装 `torch` extra。可在仓库目录外使用安装后的命令，先准备需要的 YAML 与其继承文件。真实场景结果和输入协议见[复现报告](FULL_SCENE_REPRODUCTION.md)。

## v0.2.0 正式版

[发布与升级说明](RELEASE_V02.md)列出基础 CPU 安装、可选 PyTorch、模型支持等级和检查点约定。仓库主 README 包含整体架构图与五分钟示例。[模块替换教程](COMPONENT_TUTORIAL.md)、[相机及数据契约](PYTORCH.md)、[真实 DTU TRAIN 重建和独立评价](FULL_SCENE_REPRODUCTION.md)及[论文索引](PAPERS.md)提供继续开发所需的入口。TRAIN 结果用于工程验收。

项目获授权的独立开发代码采用 [Apache-2.0](../LICENSE)。外部权重、数据集和作者代码依照各自条款。[来源审查](THIRD_PARTY.md)与[引用文件](../CITATION.cff)随源码提供。

## v0.4 研究框架开发

[模块与基准接口](RESEARCH_FRAMEWORK.md)说明了可替换代价体、外部插件、参数量匹配、固定参考评价和数据单位。 [复现实验范围](V04_VERIFICATION.md)分开记录作者融合、共同融合与仍待验收的作者协议。私有组件通过本地显式插件加载。

## 开发版算法平台

[统一运行示例](ALGORITHM_PLATFORM.md) · [模型支持矩阵](MODEL_SUPPORT.md) · [四类 Benchmark 成绩表](BENCHMARK_MATRIX.md) · [数据集协议](DATASET_MATRIX.md)。正式版使用 v0.2.0 发布文档。

[开发候选安装与扩展说明](EXTENDING_BENCHMARK.md) · [DTU 实测总表、配对覆盖和分辨率对照](results/dtu-common/README.md)

## 作者运行时与外部几何

在开发候选上使用 `pip install '.[yaml]'` 安装 YAML Benchmark 支持。
PyTorch 训练使用 `.[torch]`。作者模型通过 `--runtime-python` 选择独立环境。
BridgeMVS high 和 MonoMVSNet 使用 `--check-runtime` 核验作者 CLI 与依赖。
GoMVS 的 `--preflight` 核验权重、物理视图、标定与部署法线。
COLMAP 的 `--check-runtime` 核验 CUDA build 和 PatchMatch 入口。
[安装与复现步骤](EXTENDING_BENCHMARK.md)

`mvslib inspect-geometry` 可生成固定相机输入身份，并核查来自 SfM 或
传感器的世界坐标稀疏点。PLY/NPY 点云评价使用声明的坐标系和单位。
ETH3D courtyard 按公开曝光 DEV 登记，评分使用中央绑定的官方评价器。
[固定相机、外部几何与评价接口](EXTERNAL_INPUTS.md) ·
[已验签 DTU 结果、宏平均和覆盖配对](results/dtu-common/README.md)
