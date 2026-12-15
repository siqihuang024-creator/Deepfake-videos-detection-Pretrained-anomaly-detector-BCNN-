> 2026-12-15 实施更新：本文保留原讨论/审计语境；当前代码状态、固定学习率、dataset_plate、评分与投票以 [实施状态](IMPLEMENTATION_STATUS_2026-12-15.md) 和 [README](../README.md) 为准。文中旧默认值及旧最小片段聚合不再是当前主配置。

# Leyva实验结果对应与三角色协议

> 新选模流程见[PAPER_ALIGNMENT_UPDATE](PAPER_ALIGNMENT_UPDATE_2026-12-15.md)：不再按真实验证ELBO选best，改为保存各轮候选，人工确定一个统一验证阈值后按accuracy至少改善1个百分点选模。下文旧ELBO选模条目保留历史语境。

论文：Leyva et al., Data-agnostic Face Image Synthesis Detection using Bayesian CNNs, Pattern Recognition Letters 183 (2024), 64-70, DOI 10.1016/j.patrec.2024.04.008。本次重读PDF第3-6页，检查实验正文、表2/3、图3/4；核对作者Main.py、LIB_BCNN_stable.py及其他Python文件。原始文件不修改。

## 原文与当前实现

| 原文项目 | 原文实际报告/描述 | 当前实现 |
|---|---|---|
| 表2、表3 | FFHQ/CELEBA；按生成器、真实训练比例20/40/60/80%报告mAp | paper_table.csv按dataset、生成器、训练比例列报告mAP，比较三个视频模型；不伪造未运行比例 |
| 图3 | 真实与不同生成器的分数散点分布 | posterior_scores.png，原始MC均值，按数据集及生成器分组；另给直方图与统计 |
| 图4(a) | 模糊后mAp随滤波强度变化 | 测试裁剪图PIL GaussianBlur；参数为半径像素；原文未给完整核实现，不声称完全相同 |
| 图4(b) | 不同JPEG质量后的mAp | 测试裁剪图JPEG编码解码，quality=1-100；保留实际参数 |
| 图4(c) | 双线性缩放1、1/2、1/4后的mAp | 测试裁剪图先双线性缩小，再经同一GenD预处理；与原文256脸图尺度不同 |
| 训练监控 | ELBO平台、accuracy改善1%、文字提及test/validation差6%早停 | 保留真实validation ELBO选模、训练loss日志；不使用test选模，不编造未定义的accuracy过程 |
| 人工阈值 | 训练后检查真实分数/验证分布；各split可用不同阈值 | 独立评分 -> plot-scores -> 人工set-threshold；不再自动5%或95%分位数 |
| 作者脚本 | TestModel导出Posterior JSON，VisualizePredictions画图，RankModelROC画ROC | 保留独立导出分数/画分布；ROC只作可选诊断，不作为原文主表指标 |

在提供的原始Python中搜索average_precision、precision_recall、accuracy_score等，没有找到生成表2/3的完整AP/mAp实现。stable绘图还用5000-score变换、ROC符号与文字方向不一致，故本项目保留未变换的raw score、以高分更真固定方向，不复制这些不一致操作。

## 指标定义

主指标为mAP（0-1，不是百分数）。由于原文没有明确均值定义、作者代码缺少对应实现，当前保留本项目可复查的约定：

```text
AP_real = sklearn.average_precision_score(real_indicator, genuine_score)
AP_fake = sklearn.average_precision_score(fake_indicator, -genuine_score)
mAP = (AP_real + AP_fake) / 2
```

这不是已经证实的作者计算公式。metrics.json与HTML会显示这个限制，不能仅因都叫mAP就宣称数字完全可比。人工阈值改变硬分类，不改变基于连续分数的AP。不能把二值预测送入AP来模拟一个没有证据的论文实现。

每个数据集、生成器用同一数据集/条件下的真实样本作为参照，记录真假数量。全体混合mAP和分生成器mAP分开保存。不平衡会改变AP，本代码不擅自平衡数据。论文是图像实验；TCN主表是视频级（也可另报片段或帧），单位明确，不能混表。

## 三种角色

- train：仅真实数据，更新确定性时序模块与BNN权重分布参数。
- validation：允许真实、伪造。计算验证ELBO只用真实部分；全部可评分和画分布，人工定阈值。假验证样本不需要回归target，不进入svi.step，不作为高斯真实目标拟合。
- test：真实、伪造；冻结模型和阈值后评分。测试分布可作为最终结果展示，但set-threshold拒绝测试输入。

不再有dev或calibration数据角色。旧固定清单显式迁移：early_stop/calibration/dev -> validation，gradient_fit -> train，test -> test。旧探索样本不改名为独立测试。人物/来源先分组再拆帧，所有变体与原视频角色一致。

不编造各数据集的新比例和数量，不改动旧项目的历史候选协议。本项目尚未生成正式三角色成员。以前采用过的测试或选模数据，其历史暴露不会因改名消失。

## 人工阈值

先predict validation，再plot-scores。两类验证数据可一起观察，也可只画真实分布。人指定gamma并记录依据，score < gamma判假，否则判真。set-threshold保存验证分数哈希、查看过的类别、单位、可用的checkpoint哈希与说明；同一模型验证/测试单位须一致。

评分不需要阈值，evaluate不带decision即可产生mAP表和分布图。带decision则另导出threshold_predictions.csv。默认不自动扫描阈值、不按测试结果找最优阈值、不再声明名义5%误报。

当前视频分数仍为32帧片段MC均值分数的最小值；这不是论文原始图像操作。需要先在视频验证分布选视频阈值，不能拿单帧阈值套视频。

## 后处理实验入口

后处理在RGB人脸裁剪图、GenD预处理之前执行。同一视频每帧使用相同参数，不添加时间抖动。所有测试真假图片均采用该条件，训练和验证不变；必须重新跑GenD提取特征，不能只给原特征加噪声冒充图像压缩或缩放。

```bash
# 示例，不是声称作者确认的完整参数网格。
python run.py extract --manifest work/features/manifest.csv --split test \
  --checkpoint <同一个微调GenD.ckpt> --device cuda \
  --degradation blur --severity 1.5 --out work/test_blur_1p5

# 其余条件示例：--degradation jpeg --severity 20
#                --degradation resize --severity 0.5 或0.25

python run.py predict --checkpoint work/tcn_01/best.pt \
  --manifest work/test_blur_1p5/manifest.csv --features work/test_blur_1p5/features.npy \
  --metadata work/test_blur_1p5/metadata.json --split test --out work/tcn_blur_scores

# 使用干净验证集人工确定的同一个视频阈值，不对每种测试退化重选阈值。
python run.py evaluate --scores work/tcn_blur_scores/video_scores.csv \
  --decision work/tcn_threshold.json --method-label GenD-TCN-BNN --out work/tcn_blur_report

python run.py compare-results \
  --results work/tcn_report/metrics.json work/tcn_blur_report/metrics.json \
  --out work/paper_comparison
```

compare-results合并真正完成的分条件mAP行，画blur/jpeg/resize三栏曲线；未运行的条件显示No measured runs，不填造论文数值。输入须有相同mAP定义、评分单位，重复单元需不同method标签。

## 本次修改范围

修改数据角色、评分、人工阈值、报告与可选后处理入口。GenD/TCN/BNN网络、Gaussian观测、y=1未确认假设、SGD、裁剪和ELBO保持。未执行正式训练、20/40/60/80%分组重训或鲁棒性测试，未修改历史报告。
