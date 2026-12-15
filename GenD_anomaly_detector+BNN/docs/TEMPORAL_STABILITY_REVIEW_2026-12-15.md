# 时序稳定性复核与下一步

根据用户转来的Claude审查结果，复现了原始CNN/TCN配置的数值失败。逐帧基线仍保留lr=1e-3及整个ELBO/N；本轮不改变checkpoint选择准则。原始时序配置没有被悄悄替换，另新增三个明确命名的试跑候选。

## 实测边界

共同条件为CPU、seed42、N=6,000、batch16、32帧、逐帧L2单位长度随机1024维向量。没有真实GenD特征或测试数据。检查Gaussian guide标准差是否为0，比等到下一步构造Normal才报错更早发现失败，因此步数可能比Claude报告早一步。

| 对照 | CNN/TCN结果 |
|---|---|
| 原始输出、lr=1e-3 | 第2次更新后guide尺度已出现0 |
| 普通LayerNorm、lr=1e-3 | 第1次更新后即出现非法guide尺度；归一化后输入范数约32 |
| 仅L2输出、lr=1e-3 | 此轮对照第7步失败 |
| LayerNorm/sqrt(1024)、lr=1e-3 | 此轮对照第6次更新后尺度失败 |
| 仅降为lr=1e-4、不归一化输出 | 此轮对照第2次更新后尺度失败 |
| LayerNorm/sqrt(1024)并用lr=1e-4 | 试跑候选连续200步、参数、guide尺度和预测均有限 |

普通[LayerNorm](https://docs.pytorch.org/docs/main/generated/torch.nn.LayerNorm.html)是按特征方差归一化，并不是L2单位范数。不能把它直接等同于单位长度逐帧特征。本次实测也不支持“所有问题都只是最后一层输出范数过大”这一单一因果解释；特征方向、联合优化和随机权重梯度同样可能参与，尚未隔离因果因素。

## 新增候选，不替代既定基线

| 配置 | 处理与学习率 |
|---|---|
| configs/gend_temporal_mean_ln_pilot.json | 原始帧特征平均后做缩放LayerNorm，整体SGD lr=1e-4 |
| configs/gend_cnn1d_ln_pilot.json | 学习读出后做缩放LayerNorm，整体SGD lr=1e-4 |
| configs/gend_tcn_ln_pilot.json | 学习读出后做缩放LayerNorm，整体SGD lr=1e-4 |

temporal_output_normalization=layer_norm_unit 明确定义为：

    h = LayerNorm(z, elementwise_affine=False, eps=1e-5) / sqrt(1024)

没有可学习的归一化gain/bias；输出L2范数不超过1（允许浮点误差），小方差向量可能小于1。不是普通LayerNorm，也不严格等于L2归一化。三个候选采用同一规则，CNN/TCN参数量仍相同。

这是“归一化+更小的整体学习率”两个明确改动，同时作用于时序编码器和BNN；不是只给时序模块设置独立lr，也不是纯归一化消融或作者原方法。原始三个配置保持none/lr1e-3，视为数值未就绪的历史对照。逐帧配置gend_finetuned.json保持none/lr1e-3。旧检查点缺失归一化字段时仍按none加载，新检查点保存该字段。

56项CPU测试全部通过，包括三个新候选各200步、归一化范数/梯度、checkpoint往返及旧配置保持不变。短程有限不保证收敛、泛化或真实特征稳定。原始mean组单粒子训练损失波动也不能单独判定为数值发散；应结合非有限值、参数/输入范数及固定抽样的评估趋势观察。

可复查：scripts/stress_bnn.py --config configs/gend_tcn_ln_pilot.json --sizes 6000 --steps 200 --out work/tcn_new_stress.json。该命令只生成合成诊断，不训练真实数据；mean/CNN换相应配置即可。

## 下一步的优先顺序

1. 用scripts/locate_gend_checkpoint.py只读查找旧work内ablation_selection.json，验证ln_b128_s42及已锁定SHA256，并检查旧环境里torch/pyro/timm是否可导入定位。该脚本不调用CUDA、不训练、不修改文件。
2. 复用已人工看过的47个成功诊断窗口，生成独立的pilot-only清单，冻结GenD提取少量真实特征，分来源/角色记录范数、分量尺度及有限值。失败的第48个样本保留台账，不补换。
3. 先做逐帧BNN的真实特征小试跑，真实train更新、真实validation检查；假验证仅评分。此pilot不用于报告最终性能，也不锁定正式来源配额或证明整视频预处理合格。
4. 时序新候选再用同一批真实特征预检。实际GenD特征未必单位长度，不能宣称已经与时序输入尺度匹配；正式比较需有一致归一化的配对控制/相同调参预算。
5. 已暴露DFDC上的多人跟踪、整视频选窗、来源配额和正式清单仍须完成后，再开展正式实验。DFD和DeepSpeak官方测试继续封存。

真实验证ELBO包含KL/N_val，确实不同于KL/N_train；这是已登记的选模指标，并非本轮归一化汇总错误。更换为预测似然或训练N归一的KL将改变选模规则，应另行预先定义。本轮先保留原规则，不据本次合成压力测试修改它。
