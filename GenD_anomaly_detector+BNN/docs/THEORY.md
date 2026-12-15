# 本次计算的损失与分数

## 模型

对每个人脸帧提取 z，主线为之前微调的GenD原始1024维特征。训练本阶段不更新GenD。没有先做视频平均、L2归一化或减SVDD中心；如显式切换l2，必须重新提取并记录合同。

f_W(z) = W2 Dropout(W1 z + b1) + b2（paper_table1布局），或者在FC1输入处Dropout（author_stable布局）。输出为一个实数，不额外施加Sigmoid、ReLU、LogSoftmax。两层都包含bias。

对四组参数分别定义 p(W_j)=Normal(prior_mean, prior_precision^-1)，q(W_j)=Normal(m_j, softplus(rho_j)^2)。矩阵/向量分别使用to_event(2)/to_event(1)，model和guide中同名对应。

目标y不能由Pyro自动推断。重建配置显式指定所有真实训练观测y=1（假设）；也可逐行提供target。label只决定角色资格和评估类别，二者不会混用。

## 观测与ELBO

p(y_i | z_i,W) = Normal(y_i ; f_W(z_i), observation_precision^-1)。Pyro Normal接收标准差，所以传入 observation_precision^-0.5。

实际训练：

    SVI(engine.objective_model, engine.objective_guide, ExponentialLR(SGD), loss=TraceGraph_ELBO(...))

历史author_batch损失（非当前主配置）：

    L_B = -E_q[sum_{i in B} log p(y_i|z_i,W)] + KL(q(W)||p(W))

这由Pyro追踪model与guide的sample sites构造，不再手工添加SVDD项或额外beta_KL。对固定观测精度，其数据项等价于加权平方回归误差，但目标是明确的标量y，不是旧的128维SVDD中心。不能只把这种形式变化当作性能必然提升的证明。

历史author_batch配合elbo_reduction=sum表示批内似然+一次KL；仅在日志除batch不改变梯度。当前默认dataset_plate先使似然乘N/B，再以per_observation将整个model/guide同乘1/N，实际优化 L=-(1/B) sum_batch log p(c|z,W)+KL/N。若显式author_batch搭配per_observation，则是批目标/B、KL/B，并非全数据KL/N；两者不可混称。

每batch抽elbo_particles套权重（默认1），标准正态重参数化使均值与rho获得梯度。SGD固定lr=1e-3（lr_gamma=1），无额外裁剪；与论文衰减描述的差异明确记录。50轮；逐帧batch512、时序batch16，shuffle但不丢末批；每轮记录seen、unique_seen、batches、updates和实际lr。

## 分数

默认与stable.posterior一致：

    genuine_score(x) = mean_s f_{W_s}(z(x))

多次采样输出平均，而非平均中心距离；高分按论文式（8）视为更像真实。输出可负、可超过1，不称其为归一化概率。额外输出posterior_variance作为诊断，不能视为已校准的错误概率。

可选predictive_log_density使用logsumexp_s log Normal(target; f_{W_s}(z), sigma) - log S。这是重建的条件预测密度分数，需要一个明确固定的评估目标，不能当作p(图像)。默认不启用，论文/作者stable未确认这一评分。

逐帧参考配置`temporal_model=none`保持z[B,T,1024]以及每帧score[B,T]，不平均时间。不同权重采样构成S轴，MC期望只沿S轴计算，同一采样网络用于不同帧。

视频扩展配置`temporal_model=tcn/cnn1d`在BNN前加入确定性时序编码器和注意力读出；`mean`对照只平均原始帧特征。每个固定长度片段对应一个标量观测目标，负ELBO结构不变，时序网络也通过似然梯度更新。默认每视频恰好一段已注册32帧窗口；多片段最小值只保留在显式legacy_nonoverlapping模式。连续视频评分mAP无需阈值；逐帧多数投票需要验证帧阈值。细节见TEMPORAL_EXPERIMENTS.md；这些新增组件不属于原论文，亦不消除固定目标的常量解风险。

## 人工阈值、评估与有限结论

当前仅train、validation、test三角色。观察validation的真实或真假分数分布后人工指定gamma；不再自动选择分位数。分数<gamma判假，单位须一致。默认主表为连续分数的二类macro-AP均值mAP；作者未明确mAp平均公式，此处约定不等于确认复现。详见LEYVA_EXPERIMENT_PROTOCOL.md。

不会复制论文涉及最终测试的选模/早停描述，默认用独立validation中真实部分的ELBO选最小值，跑满50轮，可显式加patience。这是为保持训练/选模角色隔离作出的适配，记录于registration。

此实现满足可审查的架构、优化器、Gaussian观测、Gaussian guide、实际TraceGraph_ELBO计算链条；c的数值、精度数值、作者最终版本仍没有独立证据确认。因此不能报告“已复现原论文指标”或“理论/代码无歧义完全一致”。

## 2026-12-15 评分与ELBO汇总补充

B2=log Normal(c; mean_s f_s, Var_emp(f_s)+beta^-1)，Var_emp分母S。S=1时B1=B2；此时经验方差0不能用来断言权重没有不确定性。A/B1/B2来自同一套抽样；改变S保持相同seed得到嵌套前缀。

数值复核后，主优化目标改为整个全数据负ELBO/N。model与guide同乘1/N，未改变似然/KL相对权重或固定N下的最优解集合；固定lr下SGD轨迹与步长会改变。日志直接使用已归一化SVI值，不再除N；固定q验证仍按B/N加权。测试验证此更新等价于求和目标使用lr/N，以及不等长验证小批汇总一致性。见ELBO_NORMALIZATION_REVIEW_2026-12-15.md。
