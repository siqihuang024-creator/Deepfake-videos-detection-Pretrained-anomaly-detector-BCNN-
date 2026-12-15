> Latest numerical readiness: see [temporal stability review](TEMPORAL_STABILITY_REVIEW_2026-12-15.md). Original config filenames below are historical reference cases; new *_ln_pilot.json files are separate candidates, not a claimed reproduction.

# 时序对照：CelebDF微调GenD + Bayesian head

> 用户后续决定：新主配置的头为FC1后Dropout，并采用训练后人工统一阈值的验证accuracy选模，见[PAPER_ALIGNMENT_UPDATE](PAPER_ALIGNMENT_UPDATE_2026-12-15.md)。本文旧的FC1前Dropout及ELBO选模描述是历史设计；数值*_ln_pilot仍显式保留为diagnostic，不能作为新正式组。

2026-12-15：优先实验为逐帧视频均分/投票，本文描述后续时序对照；更新见 [实施状态](IMPLEMENTATION_STATUS_2026-12-15.md)。

## 三组实验

GenD加载此前在CelebDF上微调的`ln_b128_s42`权重，本阶段冻结。默认使用原始、未做L2归一化的1024维逐帧特征，不调用GenD旧分类头。这里不重新以CelebDF训练GenD，也不把CelebDF宣称为对整个系统完全未见的来源。

| 角色 | 配置 | 片段特征如何得到 |
|---|---|---|
| 时序对照 | `configs/gend_tcn.json` | GenD逐帧特征 -> 通道投影 -> 膨胀残差时序卷积 -> 可学习注意力汇总 -> 1024维 |
| 对照1 | `configs/gend_temporal_mean.json` | 同一片段的GenD逐帧特征直接平均 -> 1024维 |
| 对照2 | `configs/gend_cnn1d.json` | 与TCN完全相同的模块、参数量、读出结构，仅所有膨胀率改为1 |
| 优先逐帧基线 | `configs/gend_finetuned.json` | 单帧1024维 -> BNN；输出仍为帧级，不能直接和视频AP混比 |

所有三组视频方案都接相同的Gaussian Bayesian head：Dropout(0.2) -> 带偏置FC(1024,512) -> 带偏置FC(512,1)，没有新增隐藏激活。BNN初始化在时序模块之前执行，同seed保证三组BNN初始分布参数相同；CNN/TCN时序参数初始化也相同。

## 主线的确切计算

```text
[B,32,3,H,W]
   微调GenD（固定；可离线缓存）
[B,32,1024]
   转为[B,1024,32]，1x1 Conv降到128通道
   3个残差块，每块2次Conv1d + ReLU + Dropout(0.1)
   kernel=3，stride=1，膨胀率1/2/4，左右对称padding
[B,128,32]
   从特征学习每个时间位置的softmax权重，再加权求和
[B,128]
   Linear(128,1024)
[B,1024]
   修改后的贝叶斯头
[B] 每个32帧片段一个实数分数
```

这是离线、非因果的膨胀时序卷积版本，可读取前后帧，不是未来帧预测模型。TCN局部卷积感受野为29帧，普通CNN为13帧；两者均通过同一注意力读出读取全部32个位置。CNN和TCN参数量严格相同，平均基线不含可学习时序参数，因此参数量较少，注册文件分别记录。注意力读出是新增的显式设计，不能称为论文原始组件。

TCN/CNN在卷积之前不做帧平均。注意力是在已经建模时间关系之后汇总，不是原始帧特征的等权平均。主线训练TCN、读出和BNN；GenD不在优化器中。`GenDWithBNN`也支持完整像素输入推理；模型类别由BNN checkpoint配置决定。

## 数据单位、帧顺序与视频判定

- 缓存合同仍是逐帧`N x 1024`，`feature_unit=frame`、`temporal_reduction=none`表示**缓存没有预先平均**。时间建模由独立的`temporal_model`字段选择，不改变缓存。
- 先按video_id分组，再按原始frame_index排序；若没有索引，必须有完整、单调的timestamp_seconds。不接受仅凭CSV顺序作为运动实验依据。
- 同一video_id必须对应同一source、split、label和人脸轨迹；多脸视频需先选择/跟踪目标脸，不可让一个序列跨人物。独立clip应有独立video_id或提前明确视频成员；本实现不猜测切镜边界。
- 默认single_window要求每视频恰好一段已注册32帧，不跨video/source/track拼接，不补帧；正式预处理必须另存完整失败台账。
- 原生连续模式检查原帧号步长1及PTS严格递增，允许合法VFR；uniform模式须显式选择，不能把缺帧伪装成连续。
- 对照使用同一份帧成员与fingerprint。没有人物/切镜自动验证；由预处理保证。默认每视频一个片段评分，不需要最小值聚合。
- 只有clip_policy=legacy_nonoverlapping才启用历史切块、丢短尾和最小片段分数。这种最小值受片段数量影响，不能与逐帧投票混称。
- 同一次后验权重采样用于所有片段。MC均值沿权重采样轴计算；`clip_predictions.npz`保存每个片段的采样输出。

## 损失没有被悄悄替换

三组均沿用Gaussian标量观测与TraceGraph_ELBO，默认c=alpha=beta=1，固定SGD lr=1e-3、50轮。默认dataset_plate先按N/B缩放似然，再整体model/guide同乘1/N，优化每片段平均负ELBO；不加入额外梯度裁剪。旧版在合成数据上的不稳定不构成擅改主方法的理由，真实训练前须小规模试跑检查。CPU功能检查不保证新增时序模型以默认lr在真实特征上稳定收敛。

该目标可能学成常量；增加TCN不会自动保证学习真实运动或五官耦合。全脸GenD特征也不等同于单独五官轨迹。当前三组只检验时间结构是否有收益，不能预先声称解决OOD误报。应额外在验证数据上做帧序打乱对照；当前单元测试的顺序敏感性只证明网络能够响应顺序，不代表真实训练后确实利用了顺序。

当前固定学习率参考Stable未调用scheduler.step的实际行为；与论文衰减描述的差异须披露。任何修改均要三组同步、记录，并重新训练，不根据最终测试选择。

## 当前三角色与运行

仅train、validation、test；具体成员尚未生成。train仅真实；validation可含真假，真实部分计算ELBO选模，全部可评分并人工定阈值；test仅最终评估。不再设置开发集/校准集，不自动选择分位数阈值。

运行命令见README；指标与论文表2/3、图3/4的对应见LEYVA_EXPERIMENT_PROTOCOL.md。时序配置输出clip_scores.csv和video_scores.csv，验证与测试须使用同一单位。主报告为mAP与分数分布，图像方法到视频的适配与mAP定义不确定性明确记录。

原选定checkpoint SHA256为29104894f4c0b433a34c3bfaf8b1d909eac6f69092f85aa1961f0c8ae6ae5570。配置默认CPU，正式GPU作业在Slurm分配内把device统一设为cuda。旧稀疏缓存只能支持其实际时间粒度，不能恢复密集口型。

CPU合成数据检查不等于真实训练结果；数据清单、采样率、预处理和远程试跑仍待完成。

SGD lr=1e-3作用于整个负ELBO/N。时序N为片段数，逐帧N为帧数，不是视频数或候选池大小。详见ELBO_NORMALIZATION_REVIEW_2026-12-15.md。
