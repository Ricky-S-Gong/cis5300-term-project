# Milestone 2 执行计划

**截止：2026 年 11 月 18 日；占总成绩 5%。** 目标是跑通错误预测流程，完成评分代码、简单基线和文献支持的强基线。具体提交时刻以 Gradescope 为准。

依据：[课程要求](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26///term-project.html#milestone-2)及 11 月 10 日与 Yihao 的会议。以下为待执行计划，目前仅完成数据准备，尚无模型实验结果。技术细节见 [experiment.md](experiment.md)。

## 1. 准备工作

- **数据与环境：** 下载 M1 数据，沿用现有切分；确认 Colab GPU、模型访问权限及依赖版本，记录 checkpoint 和运行配置。
- **解析与评分：** 明确答案格式、数值比较及 probe 输出接口；先用小样例验证解析、指标和 ID 对齐。
- **200 题 pilot：** 从 train 按 seed 5300 抽题，顺序运行 1B、4B，检查答案解析率、截断率、准确率、显存与耗时；验证 1B hook 和 SAE 编码。
- **冻结协议：** pilot 后确定 prompt、token 上限和 parser，再批量生成；协议改变时重跑受影响的数据。SAE 有阻碍时先完成 raw baseline。

## 2. 实验设置

| 项目 | 设置 |
| --- | --- |
| 任务 | 在生成答案前预测 1B 是否会答错；`failure=1` 为错误类 |
| 模型 | 冻结 Gemma 3 1B IT；4B IT 本轮仅做 pilot，完整路由后置 |
| 数据 | GSM8K train 6,726 / dev 747 / test 1,319；SVAMP 1,000 留作最终迁移评测 |
| Prompt | 要求逐步解题，以 `Final answer: <number>` 结束；使用模型自己的 chat template |
| 生成 | 主实验 greedy；初始上限 1,024 tokens，pilot 截断率超过 2% 时升至 2,048 并重跑检查 |
| 标签 | 将 1B 最终数值答案与 gold 比较；解析失败计错，另存解析和截断状态 |
| Raw 特征 | 1B 第 13 层（从 0 计数）输出，最后一个非 padding 的 prompt token，1,152 维 |
| SAE 特征 | 同一 raw 向量经 `google/gemma-scope-2-1b-it` 的 `layer_13_width_16k_l0_medium` 编码，16,384 维 |
| 简单基线 | 所有题预测 train 多数类；错误概率固定为 train 错误率 |
| 强基线 | Raw 特征 + L2 logistic regression，参考 [LLMs Encode Their Failures](https://arxiv.org/abs/2602.09924v4)，不宣称复现原论文分数 |
| SAE 对照 | SAE 特征 + 同样的 logistic regression，与 raw 使用相同样本和调参预算 |
| 调参 | `C ∈ {0.01, 0.1, 1, 10}`，按 dev AUROC 选取；分类阈值先固定 0.5 |
| 指标 | 主指标为错误类 AUROC；辅助报告 average precision、Brier score、分类准确率和错误比例 |

**共同约束：** 特征只来自生成前，不能包含 gold 或生成的推理；预处理只 fit train，SAE 输入不提前标准化。核验 hook、padding 和特征维度，按 ID 对齐标签与特征。训练和选配置用 train/dev；配置冻结后做一次 M2 test 评测，不根据 test 调参。greedy 换 seed 不作为独立重复实验。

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
