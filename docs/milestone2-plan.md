# Milestone 2 执行计划

**截止：2026 年 11 月 18 日；占总成绩 5%。** 目标是跑通错误预测流程，完成评分代码、简单基线和文献支持的强基线。具体提交时刻以 Gradescope 为准。

依据：[课程要求](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26///term-project.html#milestone-2)及 11 月 10 日与 Yihao 的会议。以下为待执行计划，目前仅完成数据准备，尚无模型实验结果。技术细节见 [experiment.md](experiment.md)。

## 1. 准备工作

- **数据与环境：** 下载 M1 数据，沿用现有切分；确认 Colab GPU、模型访问权限及依赖版本，记录 checkpoint 和运行配置。
- **解析与评分：** 明确答案格式、数值比较及 probe 输出接口；先用小样例验证解析、指标和 ID 对齐。
- **200 题 pilot：** 从 train 按 seed 5300 抽题，顺序运行 1B、4B，检查答案解析率、截断率、准确率、显存与耗时；验证 1B hook 和 SAE 编码。
- **冻结协议：** pilot 后确定 prompt、token 上限和 parser，再批量生成；协议改变时重跑受影响的数据。SAE 有阻碍时先完成 raw baseline。

## 2. 实验设置

### Probe 实验矩阵

所有特征来自 **1B 第 13 层（从 0 计数）的 residual output**。表中“优先”为 M2 主实验，“扩展”为基线完成后再做；不要求把整个矩阵跑完。

| 特征与 token 选择 | Logistic regression | MLP | LSTM |
| --- | --- | --- | --- |
| Raw：最后一个 prompt token，1,152 维 | **优先：文献强基线** | 扩展：非线性对照 | — |
| SAE：同一 prompt token，16,384 维 | **优先：SAE 对照** | 扩展：非线性对照 | — |
| Raw：最后一个题目 token，1,152 维 | 扩展：位置对照 | 扩展 | — |
| Raw：题目中间 token，1,152 维 | 扩展：位置对照 | 扩展 | — |
| Raw：题目末尾 8 个 token 的均值，1,152 维 | 扩展：多 token 池化 | 扩展 | — |
| SAE：题目末尾 8 个 token 分别编码后取均值，16,384 维 | 扩展：多 token 池化 | 扩展 | — |
| Raw：题目末尾最多 32 个 token，保留顺序 | — | — | 扩展：Yihao 建议的序列 probe |
| SAE：同一最多 32 个 token 的特征序列 | — | — | 后续备选：先评估内存与训练成本 |

**Activation 怎么选：**

- **最后一个 prompt token**：chat template 加上 assistant generation prefix 后，取最后一个非 padding 位置；它可能属于格式前缀，不等于题目最后一个 token。
- **题目 token**：只定位插入 prompt 的 `{question}` 部分，不包含解题指令和 assistant 前缀；通过 tokenizer 的位置映射确认边界，不写死偏移。中间位置取 `floor((题目 token 数−1)/2)`。
- **池化／序列**：题目不足 8／32 个 token 时使用全部题目 token。均值排除 padding；LSTM 按原顺序输入，用有效序列末端的 hidden state 做分类，不能直接取 padding 末端。
- 所有表示均在**第一个答案 token 生成前**提取，不包含 gold 或生成的推理。每题的 raw 与 SAE 必须来自完全相同的位置。

### 大模型与数据

| 配置 | 选择 |
| --- | --- |
| 小模型 | `google/gemma-3-1b-it`，冻结，提供回答标签和 probe 输入 |
| 升级模型 | `google/gemma-3-4b-it`，冻结；M2 仅做 pilot，完整路由后置，不训练 4B probe |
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
| 输出上限 | `max_new_tokens=1024`；pilot 截断率超过 2% 时升至 2048 并重跑检查 |
| 标签 | 最终数值与 gold 相等为正确；probe 预测 `failure=1`，即 1B 答错 |
| 异常记录 | 解析失败计错；单独保存 `parse_ok`、`truncated` 和原始输出 |

### Probe 训练参数

以下为待 pilot 验证的起始配置；MLP/LSTM 仅在开展对应扩展时使用。

| 参数 | Logistic regression | MLP | LSTM |
| --- | --- | --- | --- |
| 结构 | L2 正则的线性分类器 | 单隐藏层 128，ReLU | 单层、单向，hidden size 128；末端状态接线性分类头 |
| 优化 | 收敛求解，最多 2,000 iterations；检查收敛状态 | Adam，学习率 `1e-3`，weight decay `1e-4` | 同 MLP |
| 训练量 | `C ∈ {0.01, 0.1, 1, 10}` | batch 64，最多 30 epochs | 同 MLP；显存不足时减 batch 并记录 |
| 模型选择 | Dev AUROC 选 C | Dev AUROC early stopping，patience 5 | 同 MLP |
| 随机种子 | 首轮 5300 | 首轮 5300；完成后可用 5301、5302 检查训练稳定性 | 同 MLP |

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

另保留课程要求的**多数类简单基线**：所有题预测 train 多数类，错误概率固定为 train 错误率。Raw logistic regression 参考 [LLMs Encode Their Failures](https://arxiv.org/abs/2602.09924v4)，不宣称复现原论文分数。

训练和选配置只用 train/dev；冻结后做一次 M2 test 评测，不根据 test 调参。指标定义、引用和运行示例写进 `scoring.md`，详细技术检查仍见 [experiment.md](experiment.md)。

## 3. 四人分工

以下为本轮建议分工，按交付物划分；GPU 批量任务按实际耗时共同分片，不要求某人独自跑完全部题目。

| 成员 | 主要负责 | 交付与交接 |
| --- | --- | --- |
| **Ricky Gong** | 数据、答案解析、协议整合及最终提交 | 维护 split/ID；实现 parser 与正确性标签；汇总 pilot 配置；整合报告、Drive 材料并协调下次 TA 会议。向 Eric/Jerry 提供统一标签接口 |
| **Eric Gu** | 模型生成与 raw activation 提取 | 实现 1B 生成、layer-13 hook 和可续跑缓存；完成 1B/4B pilot；向 Allan/Jerry 提供按 ID 对齐的 raw 特征、模型输出及运行记录 |
| **Allan Meng** | SAE 加载、兼容性检查与特征编码 | 验证 checkpoint、hook、维度、有限值、稀疏度和重建误差；交付配对 SAE 特征与检查记录，供 Jerry 训练 probe |
| **Jerry Li** | 评分、简单基线与 probe 训练 | 实现 scorer、多数类基线、raw/SAE logistic regression；用 dev 选配置，输出冻结预测及结果表；编写评分和 baseline 使用说明 |

各人写自己负责部分的方法与结果。Eric 与 Ricky 共同复核标签；Eric 与 Allan 复核生成前边界；Ricky 用 Jerry 的评分脚本独立重算报告结果。

## 4. 执行顺序与时间

| 时间 | 工作及完成标准 |
| --- | --- |
| 11/10–11 | 接口、parser/scorer 小样例和 200 题 pilot；冻结生成协议，确认 SAE 能用 |
| 11/12–14 | 生成 1B train/dev 标签及 raw 特征；先跑简单基线和 raw logistic regression |
| 11/15–16 | 完成 SAE 对照；用 dev 选配置，冻结后生成 test 标签/特征并评测 |
| 11/17 | 写报告与使用说明；从独立目录运行提交包，核对分数、页数和文件权限 |
| 11/18 | 最终检查并提交；确认下一次导师会议已预约 |

算力不足时，优先保证评分、简单基线、raw 强基线和报告；SAE 对照随后。MLP、LSTM、多 token、采样多 seed 和完整 1B→4B 路由不阻塞 M2。数据量若缩减，必须明确报告，不能把子集结果写成全量结果。

## 5. 提交清单

| 文件或事项 | 必须包含 |
| --- | --- |
| `report.pdf`（1–2 页） | 指标定义、基线方法、真实评测结果和局限；需要时给出公式 |
| `score.py`、`scoring.md` | 输入为系统预测与对应 gold；指标的正式定义及引用、命令行示例和实际输出 |
| `simple-baseline.py`、`simple-baseline.md` | 可运行的多数类基线、使用方法、样例输出及用评分脚本得到的 **test 分数** |
| 强基线代码、`strong-baseline.md` | 文献出处、依赖、训练/预测命令、配置和实测结果；将标准模型整合进自己的代码，不直接提交现成项目 |
| 下一次导师会议 | 提交前完成预约并确认时间 |

可复用代码放 `src/`，检查放 `tests/`，提交文件和 LaTeX 放 `milestones/milestone2/`。提交包需包含入口脚本依赖的模块、环境说明及可访问的预测/gold 示例，解压后能独立运行。模型权重和大型缓存放团队 Drive，不进 Git；确认 TA 可访问。

**提交前检查：** ID 无重复或遗漏；解析和指标的小规模检查通过；所有结果可由保存的预测与 gold 重算；报告不超过两页；不出现占位分数。保留 M1 历史文件，`docs/notes.md` 继续仅保存在本地，不能提交或打包。
