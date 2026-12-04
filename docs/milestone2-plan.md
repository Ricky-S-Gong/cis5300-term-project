# Milestone 2 执行计划

**截止：2026 年 11 月 18 日；占总成绩 5%。** 目标是跑通错误预测流程，完成评分代码、简单基线和文献支持的强基线。具体提交时刻以 Gradescope 为准。

依据：[课程要求](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26///term-project.html#milestone-2)及 11 月 10 日与 Yihao 的会议。以下为待执行计划，目前仅完成数据准备，尚无模型实验结果。技术细节见 [experiment.md](experiment.md)。

## 1. 准备工作

- **数据与环境：** 下载 M1 数据，沿用现有切分；确认 Colab GPU、模型访问权限及依赖版本，记录 checkpoint 和运行配置。
- **解析与评分：** 明确答案格式、数值比较及 probe 输出接口；先用小样例验证解析、指标和 ID 对齐。
- **冻结协议：** 直接按下表配置开展正式实验，不设预实验阶段。运行时检查 hook、特征维度和数值有效性；协议改变时重跑受影响的数据。SAE 有阻碍时先完成 raw baseline。

## 2. 实验设置

### Probe 实验矩阵

固定使用 **Gemma 3 1B IT 第 13 层的 residual output**：raw 为 1,152 维，匹配 SAE 编码后为 16,384 维。下面的 token 均来自完整 prompt，排除 padding。**M2 优先完成前两行的 logistic regression，其余作为扩展。**

| 输入 | Logistic regression | MLP | LSTM |
| --- | --- | --- | --- |
| Raw：末 token | **优先：raw 基线** | 非线性对照 | 不做 |
| SAE：末 token | **优先：SAE 基线** | 非线性对照 | 不做 |
| Raw：末 32 均值 | 多 token 均值对照 | 多 token 均值对照 | 不做 |
| SAE：末 32 均值 | 多 token 均值对照 | 多 token 均值对照 | 不做 |
| Raw：末 32 序列 | 使用上方均值对照 | 使用上方均值对照 | 按 token 顺序 probing |
| SAE：末 32 序列 | 使用上方均值对照 | 使用上方均值对照 | 按 token 顺序 probing |

**输入怎么取：**

- **末 token**：套用 chat template 并添加 assistant generation prefix 后，最后一个有效 prompt token 的表示。它可能是前缀的一部分；“非 padding”是取有效位置的实现要求，不是额外实验条件。
- **末 32 均值**：完整 prompt 最后最多 32 个有效 token 的表示取均值；SAE 版本先逐 token 编码，再求均值。
- **末 32 序列**：保留同一窗口的原始 token 顺序，交给 LSTM；不足 32 个时使用实际长度，屏蔽 padding，取最后有效 hidden state 接分类头。

**LSTM 是 probe，不是答案生成模型。** 它逐步读取 activations 并更新 hidden/cell state，最后预测 1B 是否会答错。单步 LSTM 不检验跨 token 信息，因此不做；序列也不再展平成几十万维输入。均值和 LSTM 使用同一窗口，用于比较池化与序列建模，具体窗口长度 32 是本项目的初始选择。

不单独比较题目末尾与 assistant 前缀，也不取题目中间位置：当前重点是 SAE 表示和多 token 信息，而非格式位置消融；对因果模型，中间位置还未看到后半题目，会引入信息量差异。所有特征均在第一个答案 token 生成前提取，不包含 gold 或生成的推理。

### 大模型与数据

| 配置 | 选择 |
| --- | --- |
| 小模型 | `google/gemma-3-1b-it`，冻结，提供回答标签和 probe 输入 |
| 升级模型 | `google/gemma-3-4b-it`，冻结；用于后续升级路由，M2 不要求运行 4B，不训练 4B probe |
| SAE | `google/gemma-scope-2-1b-it`，`resid_post/layer_13_width_16k_l0_medium`，冻结 |
| 主任务 | GSM8K：train 6,726 / dev 747 / test 1,319 |
| 迁移评测 | SVAMP 1,000，保留至最终评测，不参与调参 |
| 精度与设备 | 1B 初始不量化；按实际 GPU 选择支持的精度，记录模型版本、依赖、显存与耗时 |

### Prompt 与回答标签

以下用户消息通过各模型自己的 chat template 输入，并启用 generation prompt：

```text
Solve the problem step by step. End with Final answer: <number>.

{question}
```

| 配置 | 初始设置 |
| --- | --- |
| 解码 | Greedy，`do_sample=False` |
| 输出上限 | 固定 `max_new_tokens=2048`；记录实际截断率，不根据 test 改上限 |
| 标签 | 最终数值与 gold 相等为正确；probe 预测 `failure=1`，即 1B 答错 |
| 异常记录 | 解析失败计错；单独保存 `parse_ok`、`truncated` 和原始输出 |

### Probe 训练参数

以下为正式实验的起始配置；MLP/LSTM 仅在开展对应扩展时使用，模型选择只用 dev。

| 参数 | Logistic regression | MLP | LSTM |
| --- | --- | --- | --- |
| 结构 | L2 正则的线性分类器 | 末 token 实验采用 [MLP 建模方案](mlp-plan.md)和其中的 Colab notebook，隐藏层 128 → 64 → 32，ReLU。其他输入沿用单隐藏层 128，ReLU | 单层、单向，hidden size 128；末端状态接线性分类头 |
| 优化 | 收敛求解，最多 2,000 iterations；检查收敛状态 | AdamW，学习率 `1e-3`，weight decay `1e-4` | Adam，学习率 `1e-3`，weight decay `1e-4` |
| 训练量 | `C ∈ {0.01, 0.1, 1, 10}` | batch 64，最多 30 epochs | 同 MLP；显存不足时减 batch 并记录 |
| 模型选择 | Dev AUROC 选 C | Dev AUROC early stopping，patience 5 | 同 MLP |
| 随机种子 | 首轮 5300 | 固定 `[5300, 5301, 5302]` | 首轮 5300，可用 5301、5302 检查训练稳定性 |

在末 token 的两组 MLP 实验中，每个 seed 分别独立训练 Raw-MLP 和 SAE-MLP，共 6 次。每次保留该次 dev failure AUROC 最高的 checkpoint，平分时取最早的 epoch。

共同使用 train 拟合的逐维缩放，raw/SAE 均不中心化；SAE 必须**先编码，再做 probe 缩放**。序列缩放排除 padding。分类阈值先固定 0.5，保持自然类别比例。Raw/SAE 对照使用相同样本、调参预算和评测规则。训练 seed 与生成 seed 分开记录，greedy 换 seed 不算独立回答实验。

### Evaluation metrics

| 指标 | 用途 |
| --- | --- |
| **Failure AUROC（主指标）** | 检查 probe 能否把答错题排在更高风险位置 |
| Failure average precision | 检查错误类的检出效果；明确使用 AP，不混称梯形积分 PR 面积 |
| Brier score | 检查错误概率的预测质量，越低越好 |
| Probe classification accuracy | 按固定阈值判断“会错／会对”的准确率 |
| 1B answer accuracy、错误比例 | 描述标签分布，与 probe 分类准确率分开报告 |
| 解析失败率、截断率 | 检查标签是否受格式或输出上限影响 |

Raw-MLP 和 SAE-MLP 分别在同一 test 集上逐 seed 计算 failure AUROC，各自报告三个 AUROC 的均值 ± 样本标准差（`ddof=1`）。比较两种表示时，先在每个 seed 内计算 ΔAUROC = AUROC(SAE-MLP) − AUROC(Raw-MLP)，再报告三个差值的均值。正值表示 SAE-MLP 的平均 AUROC 更高。

该均值的 95% CI 使用题级配对 bootstrap（2,000 次，bootstrap seed 为 42）。每轮从 test 有放回地抽取与原集合等量的题目，六组预测共用同一组题目索引，遇到单一类别则重抽。每轮重算三个 seed 的配对 AUROC 差值并取均值，最后取这 2,000 个均值的第 2.5 和 97.5 百分位。区间反映固定这三个训练 seed 时测试题抽样带来的不确定性。

课程要求的**多数类简单基线**单列：所有题预测 train 多数类，错误概率固定为 train 错误率。

**文献定位：** Raw logistic regression 参考 [LLMs Encode Their Failures](https://arxiv.org/abs/2602.09924v4)，直接对应生成前成败预测；SAE probing 参考 [Are Sparse Autoencoders Useful?](https://proceedings.mlr.press/v267/kantamneni25a.html)。两者并列作为有文献依据的基线方法，不预设谁更强。后者使用特征筛选和 L1 logistic regression；本项目先采用全部 SAE 特征 + L2 的受控对照，明确是适配版本，不冒充原方法复现。SAE 的稀疏性及特征级分析价值不等于已证明更高的错误预测准确率。

训练和选配置只用 train/dev；冻结后做一次 M2 test 评测，不根据 test 调参。指标定义、引用和运行示例写进 `scoring.md`，详细技术检查仍见 [experiment.md](experiment.md)。

## 3. 执行顺序与时间

| 时间 | 工作及完成标准 |
| --- | --- |
| 11/10–11 | 完成环境、接口及 parser/scorer 检查；固定配置，启动正式生成与特征提取 |
| 11/12–14 | 生成 1B train/dev 标签及 raw/SAE 特征；先跑简单基线，再比较两种 logistic regression |
| 11/15–16 | 完成 raw/SAE 基线比较；用 dev 选配置，冻结后生成 test 标签/特征并评测 |
| 11/17 | 写报告与使用说明；从独立目录运行提交包，核对分数、页数和文件权限 |
| 11/18 | 最终检查并提交；确认下一次导师会议已预约 |

算力不足时，优先保证评分、简单基线、raw/SAE logistic regression 和报告；若 SAE 加载确有阻碍，先交付可运行的 raw 文献基线并说明限制。MLP、LSTM、多 token、采样多 seed 和完整 1B→4B 路由不阻塞 M2。数据量若缩减，必须明确报告，不能把子集结果写成全量结果。

## 4. 提交清单

| 文件或事项 | 必须包含 |
| --- | --- |
| `report.pdf`（1–2 页） | 指标定义、基线方法、真实评测结果和局限；需要时给出公式 |
| `score.py`、`scoring.md` | 输入为系统预测与对应 gold；指标的正式定义及引用、命令行示例和实际输出 |
| `simple-baseline.py`、`simple-baseline.md` | 可运行的多数类基线、使用方法、样例输出及用评分脚本得到的 **test 分数** |
| 强基线代码、`strong-baseline.md` | 文献出处、依赖、训练/预测命令、配置和实测结果；将标准模型整合进自己的代码，不直接提交现成项目 |
| 下一次导师会议 | 提交前完成预约并确认时间 |

可复用代码放 `src/`，检查放 `tests/`，提交文件和 LaTeX 放 `milestones/milestone2/`。提交包需包含入口脚本依赖的模块、环境说明及可访问的预测/gold 示例，解压后能独立运行。模型权重和大型缓存放团队 Drive，不进 Git；确认 TA 可访问。

**提交前检查：** ID 无重复或遗漏；解析和指标的小规模检查通过；所有结果可由保存的预测与 gold 重算；报告不超过两页；不出现占位分数。保留 M1 历史文件，`docs/notes.md` 继续仅保存在本地，不能提交或打包。
