# M2 建模方案：用 MLP 比较 Raw 与 SAE 末 token 表示

## 1. 实验目标与数据

用同一种 MLP 分别对 Raw 和 SAE 表示建模，预测 Gemma 3 1B IT 在 GSM8K 上的回答是否失败。两组均取第 13 层 resid_post，在完整 prompt 的最后一个有效 token 上提取表示，此时尚未开始生成。沿用 data-prep.zip 的 train / dev / test 切分（6,726 / 747 / 1,319 题）。failure=1 包括数值错误和无法解析。模型输入仅包含生成前的特征。

## 2. 输入与预处理

Raw 使用 raw_last.npy 的全部 1,152 维。SAE 使用 sae_last.npy 的连续 JumpReLU 激活。训练集 16,384 列中有 16,152 列全零，每题平均激活 58.58 列。保留出现过的全部 232 列，包括只出现 1–4 次的 49 列，以便学习特征间的交互。train 确定列索引，两组均按 train 的逐列最大绝对值缩放，零分母取 1，不中心化。dev/test 使用同一索引和尺度。

典型 sparse probing 按两类训练样本的平均激活差选择前 k 个 latent，再训练 L1 logistic regression。本实验保留全部有效 latent，用非线性分类器研究共同激活的预测价值。[Kantamneni 等，ICML 2025，§2.3](https://proceedings.mlr.press/v267/kantamneni25a.html)

## 3. 架构与训练

在 Google Colab 选择 A100，运行 [MLP notebook](../milestones/milestone2/m2_mlp_probes.ipynb)。挂载 Drive，配置 Project/data/data-prep.zip 与输出路径，将输入解压到临时磁盘。输出按运行、表示和 seed 保存至 Drive，包括设备信息、预处理参数、最佳 checkpoint、逐题预测和指标。

固定 D → 128 → 64 → 32 → 1。三个隐藏层使用 ReLU，前两个 ReLU 后使用 dropout 0.15。输出一个 logit，推理用 sigmoid。Raw / SAE 分别有 157,953 / 40,193 个参数。优化器为 AdamW，学习率 1e-3，weight decay 1e-4。使用未加权 BCEWithLogitsLoss，batch 64，最多 30 epochs。每个 seed（5300、5301、5302）分别训练 Raw 和 SAE，共六次独立训练。每次保留 dev failure AUROC 最高的 checkpoint，平分取最早 epoch，连续五个 epoch 无提升即停止。

## 4. 评测与结果汇报

模型选择完成后统一评测 test。每种表示报告三个 seed 的 failure AUROC 均值 ± 样本标准差（ddof=1），同时给出 AP、Brier score、阈值 0.5 的 accuracy，以及 parse_ok=True 子集的 AUROC。分别与相同标签和预处理的 L2 logistic regression 对照。

逐 seed 计算 ΔAUROC = SAE − Raw，报告三个差值的均值。题级配对 bootstrap 使用 seed 42，有放回地抽取与 test 等量的题目，六组预测共用索引。单类别重抽，对 2,000 个有效样本分别重新计算三组配对差的均值，取第 2.5 和 97.5 百分位。此区间衡量固定三个 seed 时测试题抽样的不确定性。
