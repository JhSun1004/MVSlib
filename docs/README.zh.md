# MVSlib 中文快速上手

这个仓库把多视图立体研究分成三层。先按[研究问题选论文](PAPERS.md)，再从[模块接口](MODULES.md)选择要替换的环节，最后对同一组参考点计算三维覆盖增损。[外部模型接入](ADAPTERS.md)说明如何复用已生成的深度图。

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
