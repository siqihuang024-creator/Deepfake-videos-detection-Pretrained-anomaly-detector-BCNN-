# 正式实验前的 BNN 方法一致性审计

> 本文是c8fa9cb审计快照。用户随后要求改用论文头布局和accuracy选模，已实施并另记于[PAPER_ALIGNMENT_UPDATE](PAPER_ALIGNMENT_UPDATE_2026-12-15.md)；下文旧布局/选模和两个入口缺口是当时发现，不表示新代码仍保留这些状态。历史机器证据保留原哈希，不改写为新版本的验证结果。

## 结论与审计范围

审计基于当前HEAD c8fa9cb及本地工作区。审查Leyva正式出版论文（Pattern Recognition Letters 183, 64–70）、本地作者LIB_BCNN_stable.py、当前BNN及实际配置、训练/评分路径，核查最近分组学习率提交的差异。本轮仅审查、运行合成验证及保存审计文档/证据，不修改训练源码、配置、原始特征、先验或初始化，不进行真实BNN更新。

结论：未发现Claude最近的分组学习率改动暗中替换BNN结构/先验/guide/观测似然。当前是“论文Gaussian概率结构 + 作者Stable结构与guide参照 + 明确的视频/优化重建”，不能称为严格完整复现论文。当前也还不是可以直接开展正式全量实验的已锁定版本；差异、参数待核实项和执行保护缺口必须先明确。

## 一、已核实的核心实现

| 环节 | 当前实际路径 | 判断 |
|---|---|---|
| 特征 | 锁定此前CelebDF微调GenD；离线缓存1024维；本阶段冻结 | 已讨论的前端替换，不是论文原小CNN，也不能称整个系统从未见过伪造监督 |
| 头 | Dropout(.2) -> 带偏置FC1024→512 -> 带偏置FC512→1；FC之间无新增激活 | 与Stable的头顺序一致；输入维度为GenD适配 |
| 先验 | 四个全局Gaussian tensor sites，包含两层权重和两层偏置；std=1/sqrt(alpha) | 默认均值0、alpha1，符合论文式(2)先验形式；不是Stable均值1 |
| guide | 各权重/偏置独立对角Gaussian，均值与rho为randn，std=softplus(rho) | 延续Stable分布族和初始化方式；不声称与作者原运行的随机数完全相同 |
| 观测 | Normal(prediction, beta^-1/2), obs=target | 已有有效数据似然；不是仅计算权重KL |
| 目标 | 固定真实目标c；主配置c1、alpha1、beta1 | 常数目标依据既有作者反馈转交记录，数值未被原文/所持Stable确认 |
| 推断 | Pyro SVI + TraceGraph_ELBO | 名称及实际接线一致，没有换成TraceEnum/Delta/MAP-only |
| 优化 | torch SGD经Pyro调度器包装；momentum0、weight_decay0；主配置lr1e-3、gamma1 | 未换Adam；gamma1下不发生指数衰减，区别于论文文字 |
| 裁剪/归一化 | 逐帧主配置clip=None，feature_normalization=none，无中心化或标准化代码 | 没有静默应用额外数值适配；可选配置不等于已自动生效 |
| 成员 | train只真；validation仅真实部分算目标；验证假不更新；source/video跨角色拒绝 | 训练边界有检查，源/目标身份关系仍依赖正式清单构建正确 |
| 打分 | 默认mean_output为同一输入S套权重输出均值 | Stable posterior参照；不等于严格证明的P(real|x) |

源码定位：models.py:40–119、engine.py:26–172、data.py:26–53、workflows.py:45–123、configs/gend_finetuned.json。实际代码中的to_event把权重维度作为一个全局事件，观测plate只缩放数据项。

## 二、最近Claude提交是否改了BNN

c8fa9cb相对b7da2da，相关训练修改为：Config新增temporal_learning_rate；Engine按标准化参数名的temporal_encoder.前缀选择时序lr；video_workflows按组记录实际lr。其余头参数仍使用learning_rate；None默认沿用原来的统一lr。Pyro官方支持optim_args按参数名返回配置。

本轮69项全套测试全部通过，0失败/错误/跳过，包括4项分组lr测试；验证给时序模块另设lr后，相同初始输入与相同随机抽样下头的第一步更新完全相同。该测试只验证分组正确，不意味着后续输入改变时头的轨迹仍相同，也不意味着已稳定收敛。

实际三个*_ln_pilot.json仍是整模型lr1e-4且输出使用affine-free LayerNorm/sqrt(1024)，没有自动改为头1e-3+时序小lr。它们是明确标注的数值候选，不能作为与逐帧头同设置的正式时序组。原时序配置保留头lr1e-3、无输出归一化；真实特征稳定性尚未验证。分组接口值得保留，但“接口正确”“候选能运行”“正式方法已经锁定”是三件事。

## 三、与论文/Stable不同的地方必须如实列出

### A. 论文与所持Stable本身存在冲突，不能假装两者完全一致

- 论文印刷页65式(2)：零均值Gaussian先验。Stable第76–79行：Normal(ones, ones)。当前均值0按论文，而不是完全照抄Stable。
- 论文表1将Dropout列在FC1后；Stable第70–72行在FC1前。当前主配置layout=author_stable采用FC1前；另有paper_table1选项，但并未自动采用。若要求逐项按论文表1，需要明确选择并另行验证，不能悄悄切换。
- Stable第75–90行model没有将y_data接入observed site，data_dist也不依赖网络输出；单输出LogSoftmax恒为0。当前有效Gaussian观测是根据论文式(2)(3)进行的重建，而不是复刻所持代码的实际训练行为。复制该缺陷不能构成有效“忠实基线”。
- 论文印刷页66描述SGD初始1e-3、指数衰减因子0.1。Stable创建ExponentialLR，却没有在TrainModel调用scheduler.step。当前固定lr遵循Stable有效行为，不能说“论文也固定”。论文未给调度频率，不自行猜每epoch/每step衰减。
- 论文按验证accuracy选最佳模型，文字还使用测试/验证accuracy差早停。当前按真实验证ELBO选模，test不参与选模；这是项目协议差异，不是相同选择准则。不能为照抄论文而把封存test引入选模。
- 论文批量印为512²，所持其他运行记录包含BS512但不构成完整Stable复现依据。当前batch512、50轮、1粒子是明确重建配置，不声称每个值均已获作者确认。

### B. 当前数值归一化不是额外随意减弱KL，但会改变固定lr下的更新

设N为真实训练观测数，B为本批观测数。当前在观测plate乘N/B、权重项只计一次，随后整个model与guide同乘1/N。优化目标的期望为：

```text
L_mean = (1/B) sum_batch E_q[-log Normal(c; f_w(z), beta^-1)]
         + KL(q(w)||p(w))/N
```

它是完整数据负ELBO/N，没有额外KL权重。固定N下，整体除以N不改变目标最优解集合；但SGD的更新尺度改变，lr1e-3不能因数值相同就等同作者实际步长。Stable第213行是svi.step后将返回数值除len(x)用于记录，不是将反向传播目标除B。

本轮额外只读trace：N10、B2时，四个先验/guide站点scale=.1，observed Gaussian站点scale=.5，符合上述推导。当前测试还验证mean目标SGD与sum目标用lr/N时的首步等价。不能为了避免讨论此差异而把整个归一化称为“完全无影响”；也不建议恢复会发散的原尺度后冒充完成复现。

### C. 选模目标带有自己的KL权重

evaluate_dataset在固定q及固定权重抽样下按B/N_val合并，无重复KL错误；期望形式为真实验证平均负似然+KL(q||p)/N_val。它不是验证后验预测负对数密度，也不是论文validation accuracy。N_val比N_train小时，选模目标的每观测KL权重更高。该行为在现有代码中明确可推导，是否换准则属于方案决定，不在本轮自动更换。

### D. B1/B2、视频和时序都属于扩展

- B1是log(mean_s Normal(c;f_s,beta^-1))；B2是在mean(f_s)、Var_emp(f_s)+beta^-1处矩匹配的log density。二者均不是Stable的raw输出均值。B2也不是显式计算论文式(6)的Hessian/Laplace预测方差。
- Mean保留为参照，B1/B2应与Mean在相同checkpoint/抽样上比较，不能只展示改善者并称原论文方法。
- U32/C32的逐帧平均/投票和CNN/TCN均不在原论文中。CNN/TCN/mean输入BNN的是一个32帧片段表示，N从帧数变成片段数，训练batch与预算、表征和聚合也变了。只统一头lr并不意味着两组唯一差别是运动学习。
- mAP当前采用(AP_real+AP_fake)/2的显式约定。所持论文未明确平均对象，Stable未找到表2/3的AP实现；不能称与原表指标已完全等同。视频AP与图像AP也不能混表。
- 验证假用于比较配置/评分是此前授权协议；BNN拟合只真，但整个系统及模型选择流程不能宣称完全没有使用伪造信息。GenD此前监督经历同样需要披露。

## 四、正式入口的具体缺口（已复现，不是声称BNN公式错误）

1. **通用训练入口未强制区分正式/诊断清单。** 当前下载的scope=pilot_only_not_formal_manifest行能通过read_manifest；所有*_ln_pilot配置也能通过validate(training=True)。目前只能靠显式命令/文件命名/登记避免误用。正式批量前需要单独入口或预运行合同检查，核对固定配置、成员、配额、完整失败台账、预处理/权重哈希，不将512帧诊断训练集冒充正式训练集。本轮仅调用解析和validate，没有用诊断样本训练。
2. **评分来源文件是可选项。** 用纯合成32行验证分数，删除/不提供scoring.json后仍能set_threshold并成功投票，阈值文件没有checkpoint/评分/S绑定。正常predict会生成sidecar且已有匹配检查；但正式入口应强制这些文件及必需字段，而不是文件缺失时降级接受。该缺口不影响本次尚未进行的训练，但会削弱正式评分的可追溯性。
3. **正式预处理和完整评估成员尚未就绪。** 现有人脸pilot仅前128帧、严格单脸，不能替代整视频/多人/歧义切镜处理。失败成员的主结果处理规则和来源配额仍待锁定；metrics只读取成功分数，不能自动从单独台账恢复全体测试分母。这是正式实验完成度问题，不是测试通过即可补足。

另外，step目前检查返回loss和参数有限，但没有主动验证softplus(rho)>0；极端负rho在有限浮点数中可能下溢为0，下一步Normal才报错。增强失败检测可以只中止并保存诊断，不能借此静默clamp标准差、加裁剪或更换初始化。本轮未改实现。

## 五、建议的执行边界

保留当前分组lr能力、真实训练隔离、有效Gaussian观测、规范ELBO缩放与Mean参照。正式执行前冻结一份可审查的方法登记：论文与Stable的取舍、c/alpha/beta的已知/未知数值、调度、选模、输入变换、评分、N定义及评估成员。资料没有明确的细节写成假设/待核实，不包装成已确认论文值。

先补正式入口的合同/来源强制校验，再做原始真实特征的短程数值试跑。任何中心化、L2、标准化、修改rho初始化、观测beta、学习率或裁剪，均作为命名清楚的适配配置和独立结果，不覆盖参照配置或沿用已有checkpoint的实验名称。该建议不表示本轮已实施这些保护或启动训练。

## 审计证据

机器可读记录：protocols/bnn_method_conformance_20261215.json，包含各配置、相关源码/论文/Stable SHA256、trace站点、上述执行保护探针和本轮69项测试结果。CPU为本地Python3.7.7、Torch1.13.1、Pyro1.8.6；这不替代服务器Python3.12/Torch2.8/Pyro1.9.1的真实BNN数值验证。原始论文与Stable未改。

参考：本地论文印刷页65式(2)(3)(5)(6)、页66表1及实验设置、页67阈值段；[出版信息](https://doi.org/10.1016/j.patrec.2024.04.008)；[Pyro按参数设置优化器](https://docs.pyro.ai/en/stable/_modules/pyro/optim/optim.html)；[Pyro scale](https://docs.pyro.ai/en/stable/poutine.html#pyro.poutine.scale)。
