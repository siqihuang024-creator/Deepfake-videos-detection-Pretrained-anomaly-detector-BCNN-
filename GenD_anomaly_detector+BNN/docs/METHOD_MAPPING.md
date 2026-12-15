# 论文、作者代码与本次实现的对应

论文：Leyva et al., Data-agnostic Face Image Synthesis Detection using Bayesian CNNs, Pattern Recognition Letters 183 (2024), 64-70, DOI 10.1016/j.patrec.2024.04.008。

本表描述原始重建的贝叶斯头。当前优先逐帧视频均分/多数投票，另有TCN、特征平均与1D CNN对照，属于用户要求的延伸实验，不是作者原始架构。其片段目标、读出与视频判定见TEMPORAL_EXPERIMENTS.md；不能因新增时序网络而声称确认了作者y_n赋值。

逐页重读并检查PDF第2页公式（1）-（8）、第3页表1及实验设置、第4-6页评分/阈值/消融。原文完整哈希及提供代码的哈希、相关行见 `source_inventory.json`。注释版 Python 只作为另一份材料，未将其注释中的推断当作论文事实。

## 对齐表

| 项目 | 论文 | 作者所供代码 | 新实现/依据 |
|---|---|---|---|
| 原始特征提取 | 三层5x5卷积，16/24/32，平均池化、Sigmoid、BN | stable 最接近；GMM 是四层2x2卷积，32/64/32/16、MaxPool | 原始CNN对照按表1；主线用用户确认的微调GenD并冻结，是明确替换 |
| 池化/激活顺序 | 表1 Conv->Pool->Sigmoid | stable Conv->Sigmoid->Pool | layout 显式选择，默认主线沿用stable |
| FC结构 | 15488->512->1，包含Dropout | stable 有偏置，两层之间没有ReLU | 主线1024->512->1；保持有偏置和无额外激活 |
| Dropout位置/概率 | 表1在FC1后，正文未给概率 | stable 在FC1前，p=0.2 | author_stable 在输入前，paper_table1 在FC1后 |
| 权重先验 | N(0,alpha^-1 I) | stable/GMM 都使用N(1,1) | 默认按论文均值0；精度配置；如要复核作者均值1，可显式改prior_mean |
| 权重后验 | 理论介绍MAP/局部高斯近似，实验说ELBO | FC权重与偏置的独立Gaussian guide，均值randn、rho randn->softplus | 保留guide结构和初始化；没有He先验或0.15尺度 |
| 观测似然 | 式（2）（3）Normal(y_n; f(z_n,W), beta^-1) | stable 的唯一obs被注释，yhat未入损失；GMM有Categorical与特征MVN | 修复为实际观察目标y的scalar Normal；每个site有正确event维度 |
| y_n赋值 | 只说明target values，未说明真实任务赋值 | ImageFolder标签只对应GMM的Categorical，不能自动对应论文Gaussian | 默认配置显式假设全部真实目标1；可使用manifest.target；不能声称作者确认 |
| 输出 | 高于假数据的真实标量；人工定阈值 | stable 对多套网络的raw output取均值；GMM是连乘特征/加权logdensity/max | 默认raw MC输出均值；不再用128维中心距离，也不默认加GMM |
| 优化器 | SGD，初始1e-3 | stable/GMM相同 | 使用真实Pyro包装SGD，momentum=0、weight_decay=0 |
| 调度 | Exponential，gamma=0.1，未给调度频率 | 创建调度但未调用step | 默认lr_gamma=1固定学习率，参考Stable未调用step；衰减仅显式历史对照，非论文调度已确认 |
| 训练轮数/batch | 50轮，batch文字写512²，存在歧义 | stable BS参数，所供运行脚本明确512 | 配置50轮、512，记录选择依据；保留末批 |
| 训练数据 | 只真实样本 | GMM假样本validation调用svi.step | train仅real；validation允许真假，真实部分evaluate_loss，全部可评分/人工阈值；test不选模 |
| 选模/早停 | 用accuracy，描述还涉及test/validation差6% | stable没有对应完整流程，GMM按假真分数比 | 独立真validation ELBO选模，默认无早停；明确协议改动 |
| 初始化 | 卷积Xavier | stable没有显式Xavier | 原始CNN对照显式Xavier；GenD使用既有微调参数 |
| 训练归一化 | 未说明小批似然缩放细节 | svi.step后除batch仅改日志，不改梯度 | 默认dataset_plate先按N/B放大似然，再整体model/guide除N；比例不变，lr作用于平均目标；author_batch仅显式历史对照 |

## 为什么不把 GMM 当作论文主方法

默认 Main.py 确实调用 LIB_BCNNGMM，但这个文件的四层卷积、16维Sigmoid输出、特征GMM与表1不同；论文未描述GMM。它还将“验证”假样本用于参数更新。把它直接加入主线会再次偏离论文。新项目采用 stable 的架构/guide、论文的高斯观测式、两者一致的优化器，修复明确实现问题。该综合结果是透明重建，不是声称找到了论文最终版本。

## 理论边界

1. 真正实现的是变分推断，不是用数千万参数的全Hessian实现Laplace公式。不能把ELBO训练说成已逐式实现（5）（6）。
2. 观测目标y=1可导致常量解，Gaussian prior与ELBO不会自动赋予真假区分能力。
3. posterior_mean 是网络输出的后验均值，不是权重后验密度值，也不是P(real)。
4. 输入改为GenD、图像改为视频、来源/选模/阈值协议不同，都会影响结果。不能预先认定此前性能差距完全由损失造成。
5. 本阶段仅真实train更新参数；validation真实部分计算ELBO，假验证可用于评分、超参数比较和人工阈值，不更新权重；最终测试未运行。

## 明确修复而非照抄的问题

- 不执行单输出LogSoftmax（恒0），不保留未使用的yhat和孤立data_dist。
- 先验与guide中每个FC权重/偏置site逐一对应；没有遗漏的GMM assignment。
- 采用显式Normal `obs=target`，保证图像/特征数据确实进入似然和梯度。
- 不在验证中调用svi.step，不拿训练循环自身充作独立验证。
- 保存当前实际ParamStore、参数、优化器/调度状态、配置，不保存空ParamStore或pickled guide函数。
- CPU/CUDA使用统一device；重载路径一致；不使用已失配的GPU/Device参数。
- 验证/预测关闭Dropout和BN统计更新，权重采样仍保留。
- 不覆盖旧目录，不改旧实现或作者源码。

当前三角色、人工阈值及论文主表mAp对照见LEYVA_EXPERIMENT_PROTOCOL.md。mAP计算约定明确记录，未声称作者确认。
