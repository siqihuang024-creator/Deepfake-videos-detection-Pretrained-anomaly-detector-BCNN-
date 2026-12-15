> 2026-12-15 实施更新：本文保留原讨论/审计语境；当前代码状态、固定学习率、dataset_plate、评分与投票以 [实施状态](IMPLEMENTATION_STATUS_2026-12-15.md) 和 [README](../README.md) 为准。文中旧默认值及旧最小片段聚合不再是当前主配置。

# Stable/Leyva方法复核与执行边界

> 后续用户指定的当前执行变更见[PAPER_ALIGNMENT_UPDATE](PAPER_ALIGNMENT_UPDATE_2026-12-15.md)：FC1后Dropout、人工统一阈值的验证accuracy选模。本页保留此前审计事实，不覆盖后续决定。

> 来源/历史核对记录：当前执行设计以[统一实验计划](FRAME_VOTING_BASELINE_PLAN_2026-12-14.md)为准。本文旧限制、较早待定状态不覆盖该计划的最新决定。

日期：2026-12-14。仅源码/论文核对与计划澄清，没有改动运行Python或训练配置，没有训练新模型。

## 依据与优先规则

- 论文：E:/PhD/文献/Data-agnostic Face Image Synthesis Detection using Bayesian CNNs.pdf，印刷页65的式(2)(3)、66的表1及实验设置、67的阈值段落。
- 作者原文件：E:/PhD/BCN_SD/BayesianConvolutionalNetwork/LIB_BCNN_stable.py；Main.py、History.sh、Log.md仅用于核对入口和参数，不能把调用GMM的脚本当作Stable实验已确认的完整记录。
- 概率模型依论文的零均值Gaussian先验、高斯目标似然和作者Gaussian guide；网络/优化器以Stable为代码参照。冲突与遗漏显式列出，不以SVDD或其他目标替换。
- 已授权适配仅包括GenD替换原CNN、视频采样/投票/时序对照，以及明确标注的评分比较。额外初始化、调度频率、梯度裁剪等不自动成为主线。

## 逐项核对

| 项目 | 核对事实 | 执行边界 |
| --- | --- | --- |
| 先验 | 论文N(0,alpha^-1 I)；Stable的权重和偏置为Normal(ones,ones) | 按论文均值0。alpha是精度，std=alpha^-1/2；不得写成同一个alpha下的协方差alpha I |
| 当前先验 | gend_finetuned.json与时序配置prior_mean=0、prior_precision=1；models.py以1/sqrt(prior_precision)设std | 当前默认N(0,I)，不是N(1,1)。alpha=1是当前显式实现值，未确认作者数值 |
| 架构 | Stable为15488->512->1，有偏置，FC之间无额外激活，Dropout(0.2)在FC1之前 | GenD适配仅改输入为1024，保留512->1及Stable布局；不另加Sigmoid/ReLU到BNN头 |
| guide | 权重/偏置均值randn、rho randn，std=softplus(rho) | 主线沿用作者初始化。较早计划softplus(-5)不是作者设置，退回独立可选对照，不自动采用 |
| 目标 | 据用户作者反馈真实目标为常数c；具体数值没有确认 | c=1继续标注可配置实现选择，不称作者确认数值 |
| 有效观测 | Stable model的data_dist无obs，Gaussian目标未接入；单输出LogSoftmax恒为0 | 按论文补齐Normal(c; f_W(z), beta^-1)观测，逐一对齐model/guide事件维度。这是明确修复，不是SVDD |
| 损失/推断 | 论文与Stable使用SVI/TraceGraph_ELBO | 负ELBO含Gaussian似然和权重KL；不加入中心损失、不加旧任意KL乘数、不用Delta取代Gaussian后验 |
| 小批量缩放 | 当前author_batch；计划dataset_plate支持N/B似然缩放，全局先验/KL一次 | 实施前须数值核对目标及归一化，不称这项细节已由原论文完整给出 |
| 优化器 | Stable为Pyro包装torch.optim.SGD；论文初始lr=1e-3 | 保持SGD、lr=1e-3；默认momentum=0、weight_decay=0，不换Adam/AdamW，不另加正则 |
| 学习率调度 | 论文指数衰减gamma=0.1但未给频率；Stable创建ExponentialLR，却未调用step；当前Engine每epoch调用step | 每epoch乘0.1是当前补足假设，不能称作者设置；频率列为待核实，不自行改成另一个猜测值 |
| 轮数/batch | 论文初始50轮，batch印为512²有歧义；提供运行记录多处BS=512，但Main.py默认64且调用GMM | 当前逐帧50轮、512张是已声明重建配置，不冒充已确认完整Stable运行；时序配置16片段不能称与作者batch一致 |
| 梯度裁剪 | Stable无该设置；当前逐帧配置无裁剪，CNN1d/TCN配置每参数张量clip_norm=1 | 时序裁剪是额外稳定性适配，不能静默保留成论文主线设置；单列待处理 |
| 选模 | 论文按validation accuracy描述选模，且提及test/validation差6%；Stable无完整对应验证流程 | 目前真实validation ELBO选模为已讨论的协议差异，不称逐项复现；测试不参与选模，不自行改验证数据成员 |
| 观测尺度 | 论文beta是否学习及数值不明；作者所说更多sample含无用信息不是推断sigma要求 | 首轮固定且明确记录；不自动加LogNormal sigma推断 |
| 图3评分 | Stable posterior为S次raw output平均，单输出max无额外作用 | 原评分作为参照，S=1/10/100/1000，同一checkpoint/输入/配对权重比较；当前代码拒绝S=1，仍待实施 |
| 图3画法 | 作者VisualizePredictions还有5000-raw_score显示变换及双对数坐标 | 展示变换不进入训练目标，不盲用5000偏移；原始分数保留，任何显示方向/变换显式标注 |
| B1/B2 | 非Stable原始评分；为此前讨论的改进候选 | 与原始平均分在同一模型/抽样上比较，不更改训练loss，不预设检测效果/原创性 |

## 实验流程

1. train/validation/test三角色，按人物/原视频隔离；下游BNN训练只真实，验证真实，测试真假。GenD此前监督经历仍披露。
2. 固定此前CelebDF微调GenD；保留逐帧1024维特征。训练帧成员先固定；均匀/连续推理采样比较共用同一逐帧BNN。
3. 先训练不加时序模块的Stable式Gaussian BNN，先检查似然梯度、缩放、收敛与退化。
4. 用原平均分和同一抽样的B1/B2画图3风格分数图；每帧一个点，权重抽样不是额外测试样本/投票帧。
5. 真实验证分布由用户人工定阈值，测试前记录；均匀32帧与连续32帧分别比较。平票判假采用截图中用户决定，首次正式实现前同步明确规则。
6. 同批连续帧再比较CNN1d/TCN；批单位、训练预算、聚合和模型容量差异显式报告。DeepSpeak、长窗口、视频backbone保留后续，不因本次复核自动加入。
7. mAP和分数图为主、AUROC补充。当前真假AP宏平均是明确约定，未确认作者公式；投票比例视频mAP间接依赖帧阈值。

## 本次结论

当前项目不能标记为“已全面对齐作者”。正式训练前需处理调度频率、时序裁剪、旧配置说明、S=1和新采样/投票等差距；保留所有历史结果。只允许明确的概率实现修复和已同意的视频/评分扩展，不自行引入新的异常检测目标。
