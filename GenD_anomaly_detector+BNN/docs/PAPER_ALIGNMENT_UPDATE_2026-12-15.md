# 用户指定的论文头布局与人工阈值选模更新

此记录覆盖此前审计中“Dropout在FC1前、真实验证ELBO选模”的当前执行状态。历史审计保留当时事实；不能再直接按其中旧命令启动新实验。本次没有真实BNN训练。

## 已明确的决定

- 论文表1（正式出版印刷页66）列为FC1、Dropout、FC2。新主配置layout=paper_table1，实际为FC1024→512、Dropout(.2)、FC512→1，不增加中间激活。作者Stable是另一顺序，保留其显式布局及旧checkpoint兼容，不修改作者源码。paper_cnn_reference此前已经选择paper_table1；本轮未修改FineToCoarse的实现。
- 论文印刷页66明确按验证accuracy选模型，故新主配置不再用真实验证ELBO选best。ELBO继续作为拟合监控，不参与新的best排序。
- 用户选择“比当前best至少提高1个百分点才更新”，解释为accuracy的绝对差>=0.01，不是相对提高1%；浮点数精度下恰好1个百分点也接受。第一轮建立参照，并列保留较早轮次。该规则可能跳过不足1个百分点的后来提升，报告同时列实际观察到的最高accuracy，不混称两者。
- 论文印刷页65/67表示检查后验/验证分布后人工定阈值，但未明确每轮训练期间如何获得accuracy阈值。保留用户人工看图原则，不自动扫描最优阈值。显式实现为：先训练并保存每轮冻结候选及验证分数；看图后由人输入一个统一阈值；用同一个阈值回溯全部轮次，按上述1个百分点规则选best。此流程是对论文缺失步骤的明确补足，不声称作者已确认这一具体顺序。
- 当前学习率仍为之前敲定的固定SGD1e-3。论文写指数衰减因子0.1，未给频率；不擅自按epoch/step猜频率。代码保留gamma/lr_step_epochs机制，未来证据明确后可以登记独立方案并重新训练；当前formal参照合同仍锁定固定lr。
- c=alpha=beta=1仍为先前显式初值，未替换为其他数值。guide、先验族、观测族、目标常数、BNN维度、GenD权重、原始特征和ELBO归一化均未为本次变更自动修改。

## 为什么先保存候选，再人工选择

无界raw输出不能直接把0.5当分类阈值。如果每轮各自搜索最优阈值，会引入未获用户选择的阈值优化。固定同一个人工gamma再比较，可以将阈值选择与各轮accuracy计算明确记录，同时不需要以test表现倒推选模。

新正式配置为selection=validation_accuracy、selection_threshold_policy=deferred_manual、min_delta=.01。每轮只有真实train进入SVI，真假validation仅在eval/no_grad下计算Mean分数。相同S和draw-seed贯穿所有轮次，逐帧参照按frame accuracy，时序按clip accuracy，均明示单位。真实validation ELBO继续记录。

训练完成时status=awaiting_manual_validation_threshold、selection_complete=false，无best.pt；50轮意味着保留50套候选，需相应磁盘空间。没有尚未定义的accuracy早停，也不照抄论文使用test/validation差距的停止方式。

在项目目录运行的示例（RUN、GAMMA须换成真实值；不是当前已执行的训练）:

```bash
python run.py plot-scores --scores RUN/selection_candidates/epoch_0001/validation_scores.csv --out RUN/validation_plot_epoch1
python run.py select-checkpoint --run RUN --threshold GAMMA --note "one manual threshold after inspecting validation distributions"
```

可检查其他候选的验证图，但最终一个gamma用于所有候选。select-checkpoint复核每轮checkpoint/分数/来源文件哈希、验证身份标签与输入成员、评分设置，拒绝test行及跨轮评分设置变化。最终只修改被选checkpoint的登记元数据，不进行任何参数更新；保存best.pt、selection_report.json、selected_validation/scores.csv、scoring.json与decision.json。为最终best哈希重绑定的验证分数保留原候选哈希及参数未变声明。

seed42主配置使用Mean、S100、draw-seed242。复用生成的decision时最终预测需保持这些设置。对B1/B2或其他S另画验证图、人工定其阈值，不把Mean的gamma跨尺度挪用。已finalize的结果不自动覆盖。

## ELBO除以N到底改变了什么

N为真正用于更新的训练观测数：逐帧为训练帧数，时序为片段数，不是全部缓存帧数、候选池大小或额外重复抽样次数。以负ELBO最小化记号：

```text
总目标 = sum_n E_q[-log p(y_n | z_n, w)] + KL(q||p)
当前目标 = 总目标 / N
```

这里先对每个观测取权重后验期望，再对训练观测求和。小批量实现中，似然N/B缩放和整体1/N合并后为本批平均拟合项 + KL/N。

因此整项除N，不是只除KL或只除拟合项；固定N时目标最优解集合不变。但SGD每步梯度也除N，同一个数值lr对应不同实际步长。可以把它理解成sum目标使用lr/N；不能声称同样写1e-3就等于原作者更新。

论文式(3)写全数据Gaussian似然乘积，转log后是求和；实验文字只说明TraceGraph_ELBO，没有明确小批量是否按N归一化。所持Stable在svi.step完成后才将返回的loss除len(x)用于记录：这不改变已经执行的反向传播，分母还是当前批大小B。Stable本身没有有效y观测，其运行也不能直接代表论文完整目标。

本项目之前为数值稳定实施整体ELBO/N，本轮保留并明确登记；没有因此加入额外KL权重。是否以后增加sum目标作为独立数值对照应另行命名，不能覆盖当前参照或静默改已有检查点含义。

## 正式/诊断执行保护

- 五份新主配置为formal、论文头布局、固定lr1e-3、deferred manual accuracy、无特征/时序输出归一化、无附加梯度裁剪。formal validate拒绝不符合该参照的数值候选。
- 现有三个*_ln_pilot为diagnostic，保留其历史布局、lr1e-4与LN设置，用于复查既有压力结果，不能冒充新正式组。主配置显式--experiment-mode diagnostic才能使用诊断成员；所有输出注明formal_result_eligible=false。
- formal训练要求scope=formal_v1，视频成员需声明track_status=verified_same_person_same_shot且track_id非空；任何pilot/diagnostic/not_identity_certified标记拒绝。登记配置指纹及训练源码哈希。这只核对预处理声明，不会从向量证明人物身份；不能靠改几个字段就算完成正式预处理。
- 正式分数必须有scoring.json及checkpoint/评分/S/draw-seed/beta完整绑定。阈值、投票、评估不再在来源文件缺失时降级接受。旧诊断表兼容保留，不将其自动升级formal。
- 尚未完成选模的formal checkpoint不能用于最终test预测。
- guide标准差下溢为0时立即报错，不自动clamp、重置、裁剪或更换初始化；只增强失败检测。

正式来源配额、完整视频跟踪/切镜、失败视频主结果处理、源目标身份清单、压缩/时间对照仍需完成。现有47窗口特征继续是诊断数据。本次没有声称正式数据就绪，没有真实BNN更新或新mAP结果，也没有自动上传GitHub/服务器。

## 核查依据

论文：本地Data-agnostic Face Image Synthesis Detection using Bayesian CNNs.pdf，印刷页65式(2)(3)、页66表1及accuracy段、页67人工阈值段；作者Stable第75–90行model及第213行svi.step。原文件只读不改。[论文出版页](https://doi.org/10.1016/j.patrec.2024.04.008)。
