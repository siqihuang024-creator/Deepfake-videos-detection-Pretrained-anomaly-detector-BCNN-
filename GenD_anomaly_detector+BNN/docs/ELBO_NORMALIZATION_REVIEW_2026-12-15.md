# ELBO 数值归一化复核

根据用户转来的 Claude 审查意见，实际复现了求和目标与固定 SGD lr=1e-3 的数值问题，并修改了本地代码。此前47项功能测试没有覆盖N=200,000、batch512、单位长度输入的连续更新，不能作为这一规模的稳定性证据。本轮完整功能测试51项通过，新增4项补上该缺口；未运行真实数据训练或测试。

## 复现及修正

输入为固定一批512个L2单位长度的随机1024维向量，不是实际GenD特征；仍使用主配置的Stable风格randn均值/rho、Gaussian观测、SGD lr=1e-3，不添加梯度裁剪，不改变特征合同。

| 全数据观测数N | 修改前求和目标 | 修改后每观测平均目标 |
|---|---|---|
| 512 | 第2步出现NaN/非有限值 | 连续20步、参数、guide尺度和预测均有限 |
| 20,000 | 第2步构造Gaussian失败；更早检查可在第1次更新后发现guide尺度已为0 | 连续20步、参数、guide尺度和预测均有限 |
| 200,000 | 同上 | 连续20步、参数、guide尺度和预测均有限 |

N=512时没有N/B放大仍会失败，因此不能将原因只归于N/B；求和损失和初始化共同决定了过大的梯度步幅。压力测试检查有限值，不要求随机单粒子训练损失单调下降，也不据此声称已经收敛。

令原始负ELBO小批估计为：

    L_hat = -(N/B) sum_batch log p(c|z,W) + (log q(W)-log p(W))

新默认elbo_reduction=per_observation：

    L_mean = L_hat/N
           = -(1/B) sum_batch log p(c|z,W) + (log q(W)-log p(W))/N

engine.py在整个model、guide外各使用poutine.scale(1/N)。似然与KL的相对比例不变，固定N下理论最优解集合不变；固定lr时SGD更新轨迹与数值行为会改变。测试在相同初始化、Dropout及权重抽样下核对：平均目标使用lr，与求和目标使用lr/N的一次SGD参数更新一致。主配置的1e-3现在作用于平均目标，不能声称其优化尺度直接等于作者Stable的1e-3。

这与Pyro官方的[整体缩放损失示例](https://pyro.ai/examples/custom_objectives.html#example-scaling-the-loss)一致；该示例同时缩放model与guide，有别于单独改变KL权重。

## 日志、验证、检查点

- 主模式下SVI.step/evaluate_loss已经返回平均目标，loss_per_observation直接返回此值，不能再次除N。训练仍以批观测数加权；验证保持相同权重抽样，以B/N合并各批，最后不足批保留。
- 原始detector.model/guide仍表述未整体归一化的概率模型；实际SVI绑定Engine.objective_model/objective_guide。测试同时检查obs有效系数1/B、model与guide各全局site系数1/N。
- elbo_reduction=sum保留为显式数值对照。旧format_version=1且未记录reduction的检查点按sum加载，新format_version=2必须保存该字段，避免旧训练被重新标注。
- 预测仍直接从Gaussian guide抽样；A/B1/B2定义与S配对规则不因ELBO整体归一化而改变。
- author_batch仍是历史对照；若配合per_observation，分母为B、KL/B，并不是主dataset_plate的KL/N。不能混用解释。

## 可复查文件

- scripts/stress_bnn.py：从主配置运行三种N各20步，可加--compare-sum复现历史失败；只生成合成诊断JSON。
- tests/test_elbo_normalization.py：全site缩放、SGD更新等价、大N压力测试及新旧检查点。
- protocols/elbo_normalization_stress_20261215.json：本地实测结果；work/中的原运行输出不提交。
- protocols/implementation_status_20261215.json：完整测试摘要、当前源码/配置/测试哈希。

## 编码混杂意见的边界

远程审计已确认当前DeepSpeak验证的真均为VP9、假均为H.264，这是混杂风险，尚未证明模型实际依赖编码。追加统一编码的对照可以测压缩敏感性，但无法保证抹去原来的压缩历史；成绩下降也可能来自伪造证据变弱、帧/跟踪成员变化，不能单独作出“原成绩来自编码捷径”的因果结论。

若实施对照，应先在验证集锁定编码器/质量、帧时间与成员、轨迹、checkpoint、评分和阈值策略；保留原始版本，另存对照。测试按预定协议评估，不用测试结果选择转码设置。DFD仍封存，也不能仅凭同一数据集或“同压缩”就宣布无混杂。

代码按提供清单均匀打乱训练帧，来源配额应在清单中先锁定；非均匀来源采样需要对应修改目标估计。标为train的fake会在read_manifest时报错拒绝，并非静默丢弃。两处现有行为不需要为这次归一化修正而改动。

真实GenD特征的范数/分量尺度、时间相关性、β变化及CNN/TCN仍需单独小规模检查；本轮有限性不保证长程收敛或检测性能。多人跟踪、正式清单和远程Pyro/CUDA验证仍未因此完成。
