# 2026-12-15 实施与验证状态

本轮 BNN 核心修正由 Codex 接手。代码入口为 `run.py`，当前操作说明为 [README](../README.md)，原始设计为 [实验计划](FRAME_VOTING_BASELINE_PLAN_2026-12-14.md)。本记录只报告已经完成的工作。

| 项目 | 实际状态 |
|---|---|
| 论文头与 Stable Gaussian guide | 1024→512→1、偏置、无中间激活；用户指定Dropout .2在FC1后；randn均值/rho、softplus标准差保留 |
| 先验/似然 | 均值 0、精度 α 的先验；观察常数 c 的有效 Gaussian 似然；默认 α=c=β=1 为显式实现选择 |
| SGD | 五份主配置固定 lr=1e-3、lr_gamma=1、无附加梯度裁剪；历史衰减/缩放仍可显式配置 |
| 小批量 ELBO | dataset_plate似然先乘N/B、全局权重位于plate外，再整体model/guide同乘1/N；似然/KL比例不变 |
| 损失汇总 | 训练按观测数加权记录归一化估计；验证固定同一套权重抽样并以 B/N 合并各批，最后不足批保留 |
| 检查点 | 每轮保存候选和验证分数；用户看图提供统一阈值后，按验证accuracy至少改善1个百分点选择best.pt；此前无best，test不参与 |
| A/B1/B2 | 三种分数由同一批抽样导出；相同 draw-seed 可配对，跨 S 为嵌套前缀 |
| S=1 | 支持；经验方差分母 S，S=1 时为 0，B1=B2；不能据此断言后验无不确定性 |
| 视频均分 | aggregate-videos 检查恰好 32 帧，输出均分；无需人工阈值即可算 mAP |
| 视频投票 | vote-videos 使用验证集人工帧阈值，至少 17 真票才判真；16:16 判假。真票比例与均分分开报告 |
| 阈值绑定 | checkpoint、score_kind、S、draw_seed、β 记录并检查；不把帧阈值用于视频评分 |
| 时间合同 | 原生模式检查原帧号步长 1、PTS 递增，接受合法 VFR；不补帧、不跨缺口拼接 |
| 时序加载 | 主配置每视频一段已选窗口；旧非重叠切块/最小片段分数仅显式 legacy 模式 |
| GitHub 范围 | 源码、配置、协议、文档、测试及原样 GenD MIT 源码；人脸/权重/数据/运行产物不包含 |

后续用户决定与实现细节以[PAPER_ALIGNMENT_UPDATE](PAPER_ALIGNMENT_UPDATE_2026-12-15.md)为准。formal入口现在拒绝诊断成员/数值候选，正式评分来源绑定强制要求；原始c8fa9cb审计及下方早期测试记录仍保留历史含义。

## CPU 验证

执行 `python -B scripts/verify_project.py`：**61 项通过，0 失败、0 错误、0 跳过**。环境 Python 3.7.7、PyTorch 1.13.1+cu117、Pyro 1.8.6；设备 CPU。完整本地输出位于忽略的 work/verification.json；可提交的摘要见 protocols/implementation_status_20261215.json。

覆盖原作者局部前向等价、Gaussian sample sites/观测梯度、SGD 更新与验证不更新、checkpoint 重载与跨批共同抽样、真实/伪造角色隔离、真实验证选模、mAP、源文件哈希；本轮额外检查：

- 固定 q 下 5 个观测拆成批大小 1/2/3/5，ELBO 归一化汇总与整批一致，最后不等长批不重复 KL。
- S=1、S=10 同 seed 的嵌套前缀；B1 logsumexp 与 B2 经验矩公式；S=1 无 NaN，B1=B2。
- 实际 SGD 更新后学习率不衰减；VFR 原生连续帧被接受，缺帧和不完整单窗口报错。
- 32 帧的 16:16 判假、17:15 判真；缺帧、重复、间隙、评分来源不符被拒绝。
- CLI 加载合成 checkpoint → S=1/B2 预测 → 无阈值视频均分 → mAP。

功能测试中的小合成输入不代表真实 GenD 分布；时序集成测试使用小学习率测试接线。没有声称新增时序网络以默认 lr 在真实特征上稳定训练。主配置依然遵守固定 SGD 和无额外裁剪；若后续真实试跑不稳定，须先记录证据再决定是否另设适配对照。

## 尚未完成，不能称为“可直接批量正式训练”

1. 远程审计已完成9,144个候选头信息、3个指定验证样本PTS核查。DeepSpeak验证真/假编码分别全为VP9/H.264。未全量逐帧解码，不证明全部跟踪合格；压缩敏感性对照待预先设计。
2. 需要用已暴露的 DFDC 验证视频做多人跟踪、歧义/切镜断轨和整视频窗口选择诊断。当前单脸、前 128 帧脚本仍只是诊断，不是正式预处理器。
3. 锁定轨迹和窗口规则、HDTF/DeepSpeak 来源配额、测试失败处理；保存正式清单、身份边界和哈希。检测失败视频保留完整台账，分报覆盖率。
4. 远程现已安装并验证Pyro1.9.1，CUDA提取1504帧完成，本地缓存哈希与几何诊断通过；真实BNN的CUDA更新和收敛仍需短程试跑，再开展 β、种子和模型组对照。
5. β 候选/种子/主 S 等搜索协议仍需固定；自动搜索与可学习 β 不是本轮已完成内容。固定时长对照也尚未生成帧清单。

本轮未运行真实数据训练、超参数搜索或封存测试；没有新 mAP 结果。旧实验、原作者 Stable 文件与 third_party/GenD 均不修改。

Git 分发补充：项目 .gitattributes 禁止自动换行转换，以保持原始文件 SHA256 可核验。上游 .gitignore 忽略 config，因此首次提交需显式加入 third_party/GenD/config/datasets 下的 8 份原有文本划分表；它们不包含视频、图像或模型权重。

分发说明：third_party/GenD 的 Python／配置／许可证保持原样；原始105文件哈希清单保留。上游示例数据/媒体及本实验不使用的 ForAda CLIP 压缩词表不纳入本项目 GitHub 目录，详见 third_party/GenD_PROVENANCE.json 的 publication_exclusions；GenD PE 提取不依赖这些文件。

## 后续数值复核（同日）

旧求和ELBO+lr=1e-3发散已复现。修正、51项测试与三种N各20步压力测试见 [数值复核](ELBO_NORMALIZATION_REVIEW_2026-12-15.md)。学习率作用于每观测平均负ELBO，日志不重复归一化；新检查点格式2保存该约定，旧格式1按sum加载。51项包括原47项与新增4项；短程有限不等于已证明真实训练收敛。

## Temporal follow-up

The three new scaled-LayerNorm/lr1e-4 pilot configs each passed 200 synthetic steps (N6000, batch16); original raw CNN/TCN configs remain numerically unready. Current full suite: 56 passing tests. See [temporal review](TEMPORAL_STABILITY_REVIEW_2026-12-15.md). No real-data training or final evaluation has run.

## Feature preflight preparation

The preparation-stage suite had 61 tests. Remote installation and GPU extraction have since completed, and downloaded cache hashes/geometry were verified locally; see [measured results](REAL_FEATURE_GEOMETRY_2026-12-15.md). The later full suite had 65 passes; this geometry follow-up separately passed four new tests. No real BNN training has run.
