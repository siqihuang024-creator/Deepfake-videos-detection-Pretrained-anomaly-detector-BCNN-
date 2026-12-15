# 已授权的下一步：独立L2缓存与GPU逐帧BNN诊断

用户在输入适配可行性结果之后确认继续。本阶段采用逐帧L2作为独立登记的输入预处理，不改Gaussian BNN模型、先验/guide/似然、c/alpha/beta、初始化、Dropout、固定SGD1e-3或负ELBO/N。模型源码models.py与优化器实现engine.py相对此前核定版本SHA256保持不变；新增的是缓存转换、输入合同和命名明确的适配配置。

## 配置与合同

- gend_finetuned.json仍是原始特征参照；不覆盖。
- gend_finetuned_l2_registered.json为新的逐帧L2适配配置：normalization=l2、input_adapter_profile=gend_frame_l2_v1，其余BNN数值超参数及选模规则与参照一致。formal仍拒绝诊断成员；此文件不表示正式数据已经就绪。
- gend_finetuned_l2_diagnostic.json明确为diagnostic，供当前47个成功窗口使用，不得称正式实验结果。
- scripts/derive_l2_cache.py核对raw缓存哈希、成员和feature_index，使用F.normalize(p=2,dim=1,eps=1e-12)，写到新目录。原始特征/manifest/metadata均不修改。源哈希、转换脚本哈希及环境保留；派生缓存元数据明确l2。
- 输入合同除核对normalization和文件哈希，还检查注册的适配类型、eps、来源记录，以及实际向量有限且为单位范数。不会只把raw元数据改成l2就接受。
- 零/极小范数、非有限值、重复/缺失索引、已有输出目录均拒绝；不静默丢样本。默认拒绝最终test缓存转换；正式方法冻结后才显式允许。
- 当前注册只针对逐帧BNN，不自动用于CNN/TCN。时序输出仍需单独验证。

## 此次实际要运行什么

scripts/run_l2_diagnostic.py只接受已审查的GenD检查点及原始特征哈希，复核48视频台账和1504帧缓存，创建独立L2缓存，然后通过实际train工作流运行：

| 用途 | 数量 |
|---|---:|
| train真 | 512帧，16视频 |
| validation真 | 256帧，8视频 |
| validation假 | 736帧，23视频 |
| 原始失败视频 | 1，继续留在台账，不替换 |

train只有真样本进入SVI；验证假只评分。使用论文FC1后Dropout、50轮、batch512、S100、seed42、固定lr1e-3。该子集每轮只有1个训练批，因此50轮=50次更新。此前两个种子的1000步CPU输入适配诊断是另外的稳定性证据，不应与这次GPU流程诊断或正式训练混称。

训练完成时应为awaiting_manual_validation_threshold，无best.pt。每轮保存checkpoint和验证分数；封存测试不访问。本阶段验证假比例较高，accuracy选择会受类别比例影响，不能把诊断accuracy当正式性能。

## 输出与人工阈值

根目录下l2_features为独立派生缓存；training下保留50套候选、history.csv、registration.json与completion.json。review.zip仅含配置、来源/完成状态、训练日志及各轮验证CSV/评分来源，不包含checkpoint、特征数组或人脸。

GPU运行后下载review.zip到本地，对全部保存轮次生成并检查验证分布图，再人工确定一个统一阈值。记录阈值是在查看全部候选验证分布后确定；不只根据某一轮的图选阈值，也不自动搜索最大accuracy阈值。使用同一阈值回溯各轮，比当前best至少提高1个百分点才更新；不接触test。

## 资源与代码分发

依照用户要求，GPU阶段申请12 CPU、1 GPU、16GB内存，30分钟仅为诊断预算。转换复用已有raw特征，不再运行GenD或视频解码。环境验证仅导入现有Torch/Pyro/NumPy，不再次安装或升级依赖。

代码包为artifacts/l2_bnn_diagnostic_20261215/code.zip；源码、配置、协议与测试由用户在本地手动提交/推送GitHub，数据/权重/运行产物继续忽略。新代码包与此前只提特征的08669399包不同，不混用。运行指令和包哈希由本轮最终回复提供。

本地84项全套测试通过。新增4项检查转换与Torch现有规则一致、源与成员不变、拒绝坏缓存/封存test/重复输出，以及BNN超参数/初始参数/相同输入预测不变。实际1504帧本地派生缓存也通过合同检查；本地派生数组哈希不要求与不同Torch环境的服务器逐比特相同，服务器须记录其自己的派生结果与环境。

GPU流程尚待用户在服务器执行；当前没有可报告的正式检测结果。正式来源配额、完整视频跟踪、失败成员处理与编码/时间对照仍需完成。
