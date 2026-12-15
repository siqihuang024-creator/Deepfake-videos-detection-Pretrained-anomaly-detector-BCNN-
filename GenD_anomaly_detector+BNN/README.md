# GenD + Leyva Gaussian Bayesian head

最新下一步为[已登记的L2输入适配诊断](docs/L2_DIAGNOSTIC_NEXT_STEP_2026-12-15.md)：复用已提取原始特征，新增独立L2缓存和配置，BNN数学定义及训练设置不变。当前47窗口仅作diagnostic；formal数据保护继续有效。

当前优先实验：**固定此前 CelebDF 微调的 GenD → 逐帧 BNN → 视频均分／32 帧多数投票**。时序平均、1D CNN、TCN 是后续对照。BNN 核心修正及 [ELBO 数值归一化](docs/ELBO_NORMALIZATION_REVIEW_2026-12-15.md) 已实现并用 CPU 合成数据验证；尚未开展本轮真实数据训练。完整进度见 [实施状态](docs/IMPLEMENTATION_STATUS_2026-12-15.md)，数据检查见 [预处理记录](docs/PREPROCESSING_REVIEW_2026-12-15.md)。

## 已实现的方法

- 1024→512→1，含偏置，按论文表1在 FC1 后、FC2 前放 Dropout=0.2，两 FC 之间没有激活。Gaussian guide 保持 Stable 的 randn 均值/rho 初始化，标准差 softplus(rho)。GenD 冻结。旧 checkpoint 保留原布局，不会随新默认值改变。
- 论文 Gaussian 先验均值 0、精度 α；Gaussian 观测 `Normal(c; f_W(z), β⁻¹)`。默认 α=c=β=1 是明确的初始选择，数值未获作者确认。
- SVI + TraceGraph_ELBO，SGD 固定学习率 1e-3，无 momentum/weight decay，主配置无额外梯度裁剪。每步 1 个 ELBO 粒子，50 轮，逐帧 batch=512。
- 默认 `dataset_plate`：每批似然乘 N/B，全局权重位于 plate 外，KL 不乘 N/B。再以 elbo_reduction=per_observation 把整个 model 和 guide 的 log 概率同乘 1/N，优化每观测平均负 ELBO。似然与 KL 相对比例不变；SGD lr=1e-3 作用于平均目标，不能与 Stable 的学习率尺度直接等同。SVI 返回值已归一化，日志不再除 N；验证在固定同一套权重抽样下按 B/N 合并各批，避免重复累计 KL。
- 训练仅用真实样本更新，真实验证 ELBO 仅监控。保存每轮 checkpoint 与真假验证分数；训练后先看图，由用户填写一个统一阈值，再回溯各轮 accuracy，比当前 best 至少提高1个百分点才更新。未确定阈值前没有 best.pt，不能开始正式测试。论文没有明确训练期阈值流程，这一分步做法及1个百分点解释是显式补足，详见[本次方法更新](docs/PAPER_ALIGNMENT_UPDATE_2026-12-15.md)。
- 主配置为 experiment_mode=formal：拒绝诊断清单与数值试跑参数，要求正式预处理登记 scope=formal_v1、同人同镜头轨迹；源文件及有效配置哈希随训练登记。该入口检查不能替代真实跟踪或完整失败台账。试跑须显式 --experiment-mode diagnostic，输出不能称正式结果。

## 评分与视频单位

| 名称 | `--score-kind` | 定义 |
|---|---|---|
| A：作者均分参照 | `mean_output` | MC 原始输出均值 |
| B1：混合预测密度 | `predictive_log_density` | log mean_s Normal(c; f_s, β⁻¹) |
| B2：矩匹配辅助 | `moment_matched_log_density` | 均值 mean(f)，方差 Var_emp(f)+β⁻¹ 的 Normal 在 c 的 log 密度 |

高分方向为真实。三种值均非 P(real)，B1/B2 也非 p(图像)。一次 predict 同时导出三种评分字段；genuine_score 使用所选列。保持 checkpoint、draw-seed 相同可配对比较；S=1/10/100/1000 使用嵌套抽样前缀。Var_emp 分母为 S；S=1 时为 0，不能据此声称后验没有不确定性。

- aggregate-videos：选定 32 帧的评分均值，直接计算视频 mAP，**无需阈值**。
- vote-videos：先按验证集人工帧阈值 γ 判帧真假，再投票；至少 17 帧真才判真，16:16 判假。同时导出视频均分和真票比例，后者的 mAP 间接依赖 γ。
- mAP 明确采用 (AP_real + AP_fake)/2；分报两类 AP、真假数量及生成方法。Leyva 原文的精确平均公式仍未确认。

所有视频组须使用同一份已注册的帧清单。原帧号连续且 PTS 递增即可；允许原生可变帧间隔，不把缺帧后剩余帧重新编号。原生 FPS 为主，另做分层分析和固定时长对照；低帧率窗口无法提供 32 个不同原帧时不得复制凑数。frame_sampling=uniform 必须显式选择且先生成合规清单。

时序配置现在要求每视频恰好一段 32 帧；窗口由预处理提前选定，加载器不猜人物或切镜边界。只有显式 clip_policy=legacy_nonoverlapping 才启用历史切块／最小片段分数规则。

## 安装和 CPU 核验

```bash
python -m pip install -r requirements.txt
python -B scripts/verify_project.py
python run.py describe --config configs/gend_finetuned.json
```

GPU 环境需要匹配的 CUDA PyTorch；提取 GenD 特征另需 requirements-gend.txt。本地核验不证明远程依赖、CUDA 或真实训练稳定性。原作者代码、旧实验结果和 third_party/GenD 不修改；GenD MIT 许可证及原文件哈希保留。

## 正式清单就绪后的运行顺序

以下是**命令模板**，路径需要换成实际已核查清单与文件；当前尚未生成这份正式缓存。为便于在 Bash 中复制，示例每条命令写在一行。

```bash
# 1. 已跟踪/裁剪的原始帧 → 冻结 GenD 逐帧缓存
python run.py extract --manifest frames.csv --image-root faces --checkpoint finetuned_gend.ckpt --expected-sha256 CHECKPOINT_SHA256 --device cuda --out work/features_v1

# 2. 仅真实 train 更新；保存各轮候选和验证分数，尚不选 best
python run.py train --config configs/gend_finetuned.json --manifest work/features_v1/manifest.csv --features work/features_v1/features.npy --metadata work/features_v1/metadata.json --device cuda --seed 42 --observation-precision 1 --out work/bnn_beta1_seed42

# 3. 看候选的验证分布；可检查其他轮次，GAMMA必须由用户填写
python run.py plot-scores --scores work/bnn_beta1_seed42/selection_candidates/epoch_0001/validation_scores.csv --out work/selection_plots_epoch1
python run.py select-checkpoint --run work/bnn_beta1_seed42 --threshold GAMMA --note "manual inspection of validation score plots; one threshold for all epochs"

# 4. 选出的同一 checkpoint 再比较 B1/B2；这与选模用的Mean评分分开
python run.py predict --checkpoint work/bnn_beta1_seed42/best.pt --manifest work/features_v1/manifest.csv --features work/features_v1/features.npy --metadata work/features_v1/metadata.json --split validation --device cuda --draws 100 --draw-seed 101 --score-kind predictive_log_density --out work/val_b1_s100

# 5a. 连续分数主表，无需阈值
python run.py aggregate-videos --scores work/val_b1_s100/frame_scores.csv --out work/val_mean
python run.py evaluate --scores work/val_mean/video_mean_scores.csv --out work/val_mean_metrics

# 5b. B1有不同的分数尺度；若报告B1投票，重新看其验证分布，人工填写GAMMA_B1
python run.py plot-scores --scores work/val_b1_s100/frame_scores.csv --out work/val_plots
python run.py set-threshold --scores work/val_b1_s100/frame_scores.csv --threshold GAMMA_B1 --note "manual B1 validation inspection" --out work/frame_decision.json
python run.py vote-videos --scores work/val_b1_s100/frame_scores.csv --decision work/frame_decision.json --out work/val_vote
python run.py evaluate --scores work/val_vote/video_vote_scores.csv --out work/val_vote_metrics
```

β、种子、评分、S、窗口、阈值和覆盖率处理固定后，才用 --split test 评分。每种评分/S 对应独立阈值文件；代码检查 checkpoint、评分种类、S、draw-seed 和 β 绑定。不向视频投票的结果套用原帧阈值。

select-checkpoint会生成selected_validation/scores.csv及decision.json，绑定最终best.pt。若直接复用这一Mean阈值，预测须使用登记的Mean、S和draw-seed（seed42默认S100、draw-seed242），不能换成示例B1/seed101后继续使用同一阈值。正式分数缺少scoring.json或必需来源字段时拒绝阈值/投票/评估。

Slurm 必须在计算节点分配内执行 GPU 命令，例如：

```bash
srun --partition=batch --nodelist=hefest --gres=gpu:1 --cpus-per-task=12 --mem=16G --time=00:30:00 --job-name=bnn-pilot "$python_bin" -u run.py train --config configs/gend_finetuned.json --manifest "$cache/manifest.csv" --features "$cache/features.npy" --metadata "$cache/metadata.json" --device cuda --experiment-mode diagnostic --out "$run_dir"
```

在新项目根目录执行；python_bin/cache/run_dir 须先设置。30 分钟仅是小规模试跑预算，并不保证 50 轮完成。远程Pyro1.9.1的CPU验证和GenD CUDA提取已完成；真实BNN CUDA更新仍需验证。上述试跑显式标记diagnostic，正式训练必须使用合规正式清单及formal配置。

## 仍需完成

1. CPU 审计已完成9,144个候选头信息与3个样本PTS核查；DeepSpeak验证真均VP9、假均H.264，需独立压缩敏感性对照，不能据此断言模型已利用编码。
2. 用已暴露的 DFDC 验证视频做多人跟踪及整视频扫描诊断；DFD 和官方测试不用于调整规则。
3. 锁定目标轨迹、窗口选择、HDTF/DeepSpeak 来源配额、测试失败处理；保存正式清单及哈希。检测失败视频保留台账并分报覆盖率。
4. 确认远程 Pyro/CUDA，先少量真实特征检查梯度、损失、输出尺度及 ELBO 数值稳定性，再跑 β/种子对照。若不稳定，先报告证据，不能悄悄加裁剪或更换初始化。

代码与配置可保存至 GitHub；artifacts/、work/、tmp/、人脸图、数据、权重与本地环境不入库。CPU 合成测试通过不代表已获得真实实验结果。

分发说明：third_party/GenD 的 Python／配置／许可证保持原样；原始105文件哈希清单保留。上游示例数据/媒体及本实验不使用的 ForAda CLIP 压缩词表不纳入本项目 GitHub 目录，详见 third_party/GenD_PROVENANCE.json 的 publication_exclusions；GenD PE 提取不依赖这些文件。

可运行 python -B scripts/stress_bnn.py --compare-sum --out work/stress_new_run.json 复查合成数值压力测试。旧格式1检查点按sum加载，新格式2明确记录elbo_reduction；评分公式不变。短程有限不保证收敛或真实特征稳定。

## Temporal pilot update (2026-12-15)

Original CNN/TCN configs remain numerical reference cases and are not ready for formal training. Plain LayerNorm or L2 alone did not pass the tested stress case. New separate configs `gend_temporal_mean_ln_pilot.json`, `gend_cnn1d_ln_pilot.json`, `gend_tcn_ln_pilot.json` use affine-free LayerNorm/sqrt(1024) and SGD lr=1e-4 for the entire temporal+BNN model. All three passed N=6000, batch16, 200 synthetic updates. This is a two-change pilot, not a pure normalization comparison. The raw frame baseline stays at lr=1e-3. See [temporal review](docs/TEMPORAL_STABILITY_REVIEW_2026-12-15.md).

The diagnostic real-feature extraction and geometry measurements are now complete; a short raw-feature BNN numerical trial is next. Full-video/multiface preprocessing and formal manifests are still required before the actual experiment.

## Real-feature preflight

The locked GenD checkpoint was hash-verified remotely. Pyro1.9.1 installation and CPU SVI verification succeeded without changing Torch/NumPy, and CUDA extraction completed for 47 windows/1504 frames; the failed video remains in the 48-video ledger. Downloaded cache hashes and geometry were checked locally with `scripts/diagnose_feature_geometry.py`; see [measured results](docs/REAL_FEATURE_GEOMETRY_2026-12-15.md). No feature preprocessing was applied and BNN updates remain zero. Real BNN CUDA updates and convergence are still unverified. The previous full suite had 65 passes; four new geometry tests passed separately.
