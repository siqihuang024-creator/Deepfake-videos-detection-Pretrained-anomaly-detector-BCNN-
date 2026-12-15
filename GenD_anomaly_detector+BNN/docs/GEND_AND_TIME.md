> 2026-12-15 实施更新：本文保留原讨论/审计语境；当前代码状态、固定学习率、dataset_plate、评分与投票以 [实施状态](IMPLEMENTATION_STATUS_2026-12-15.md) 和 [README](../README.md) 为准。文中旧默认值及旧最小片段聚合不再是当前主配置。

# GenD部分与时间轴

## 代码现在就在新目录内

```text
GenD_anomaly_detector+BNN/
  third_party/GenD/
    src/model/GenD.py                      原始GenD模型，含forward与训练逻辑
    src/encoders/perception_encoder.py     原始PE图像编码器
    src/heads/head.py                      原始分类头
    src/config.py                         原始配置
    LICENSE                               原始许可证
  third_party/GenD_PROVENANCE.json          105个文件的来源、哈希
  leyva_bnn/gend.py                        加载微调checkpoint的适配器
  leyva_bnn/pipeline.py                    完整GenD -> 可选时序编码 -> BNN接入
  leyva_bnn/temporal_encoder.py            TCN、1D CNN、帧平均对照
  leyva_bnn/video_data.py                  固定长度片段、排序和覆盖统计
  leyva_bnn/models.py                      贝叶斯头
  leyva_bnn/temporal.py                    序列排序与offsets，不做时间聚合
```

之前新目录只有直接调用timm的加载适配器，没有完整GenD源码，这个问题已经补齐。源码从旧项目原样复制，不包含Git内部文件或编译缓存，没有改动原文件。底层PE ViT仍是原项目依赖的timm实现，不应把外部库再误认为缺少GenD源码。

`gend.py`现在加载的基类来自**本目录**的`third_party/GenD/src/encoders/perception_encoder.py`，实际使用其forward与preprocess。外层适配只把初始化的`pretrained=True`换为`False`，避免下载官方权重；之后严格加载选定的微调checkpoint的全部`feature_extractor.backbone.*`参数。原始源码本身保持不变。

我们替换的是原始GenD分类头：保留之前微调后的PE编码器，后接当前贝叶斯头。所以主线不会调用旧的二分类头，也不会重新使用官方初始权重。当前阶段冻结GenD，是用户已经确认的训练选择。

## 图像模型不等于时序模型

GenD每次处理一张图片（或一个图片batch），并没有将不同视频帧建成时间模型。图像内部的空间patch/token运算与跨帧时间平均是不同事情。

完整接入接口：

```python
from leyva_bnn.pipeline import GenDWithBNN

model = GenDWithBNN(
    gend_checkpoint="之前微调的best_auroc_video.ckpt",
    bnn_checkpoint="本项目训练的best.pt",
    device="cuda",
)
# frames必须按model.gend.preprocess处理；B个视频，每个视频T帧。
result = model(frames)                      # [B,T,3,H,W]
features = result["features"]              # [B,T,1024]
scores = result["genuine_score"]           # 逐帧配置[B,T]，时序配置[B]
samples = result["weight_draw_outputs"]    # 逐帧配置[S,B,T]，时序配置[S,B]
```

内部为了批量计算临时reshape为B*T张图片，算完恢复B/T轴。时序配置随后读取完整序列，输入T必须等于checkpoint记录的sequence_length。MC平均仅发生在S维度；只有mean对照直接在T维度平均原始特征，TCN/CNN在时序卷积之后使用可学习读出。

这个类是完整推理接入；主线训练使用同一个GenD编码器预提取逐帧特征，再训练时序模块和贝叶斯头，因此不需要每个epoch重新跑已冻结的GenD。

## 变长视频如何保存

逐帧特征为N×1024数组；`sequence_index.npz`包含每个视频的offsets和feature_indices。它们能恢复每个视频的T×1024矩阵，不会将其平均为1024维。

旧逐帧配置预测导出：

- `frame_scores.csv`：每一帧一行，含sample/video/source、原帧索引、可用时间戳、分数。
- `frame_sequences.npz`：按视频时间顺序保存每帧后验均值/方差、分数、N×S采样输出；offsets恢复变长序列。
- `video_sequences.csv`：每个视频的序列范围与长度，**没有视频平均分数**。

已知帧索引优先排序；缺失索引保持manifest顺序并标为未知。时间戳不知道就是NaN（在NPZ中），不从未知fps编造。frame_index不是秒数。

## 当前视频扩展

TCN主线与CNN/平均对照现已接入，详见TEMPORAL_EXPERIMENTS.md。它们输出clip_scores.csv、clip_predictions.npz、video_scores.csv；视频分数预先固定为所有完整片段分数的最小值，不做帧分数平均。

set-threshold/evaluate检查frame/clip/video单位一致，视频阈值由人工观察validation视频分数后指定。增加时序网络不保证固定y=1目标能够学到运动或五官耦合，仍需真实实验验证。
