# 时序编码器单独学习率与稳定性复核（2026-12-15，Claude）

## 代码改动

- `Config.temporal_learning_rate`（默认 `null`）：为数值时，**只**作用于时序编码器参数（Pyro 参数名前缀 `temporal_encoder.`）；BNN 头（`variational_head.*`）始终使用 `learning_rate`。只允许 `cnn1d`/`tcn` 使用；`mean` 无可训练时序参数，设置即报错。
- `Engine.learning_rates_by_group()` 报告实际 SGD 学习率，按 `bnn_head` / `temporal_encoder` 分组。
- 时序训练日志 `history.csv` 新增 `bnn_head_learning_rate`、`temporal_encoder_learning_rate`；`learning_rate_used` 改为记录 BNN 头的学习率（此前取排序后的第一个值，分组时会误记为时序学习率）。
- 默认 `null` 时行为与改动前完全相同；现有配置均未修改。
- 新增 `tests/test_temporal_learning_rate.py`（4 项），全套 65 项通过。

## 合成数据压测结论（单位范数随机特征，CPU）

| 设置 | 结果 |
|---|---|
| TCN/1D CNN + 输出 LN，BNN 头 1e-3，时序 1e-4 / 1e-5 / 1e-6 | 第 7–15 步发散 |
| 逐帧基线，batch 16 或 512，特征两两近似正交（平均余弦≈0） | 600–800 步稳定 |
| 逐帧基线，特征平均余弦 0.5 | 稳定 |
| 逐帧基线，特征平均余弦 0.92 / 0.99 | 第 38 / 14 步发散 |

时序编码器学习率降到 1e-6（几乎冻结）仍发散，说明发散并非主要来自时序参数的更新步长，而是 **randn 初始化、无激活的 BNN 头在 SGD 1e-3 下遇到高度相似的输入**。时序编码器的 LN 输出在不同片段间高度相似，从而触发；逐帧基线遇到高度相似的特征同样发散。因此暂不改动 `*_ln_pilot` 配置。

## 待真实特征确认

真实 GenD 特征预检除范数外须报告**样本间平均余弦相似度**。若真实帧特征高度相似，逐帧 Leyva 基线本身也可能发散；可考虑的、位于 GenD 与 BNN 之间的处理是用真实训练集统计量做特征中心化/标准化（数据预处理，不改 BNN 先验、guide、似然、优化器），需用户决定。
