# GHM 补实验任务清单与现有结果复用

**2026-11-07 用户决策：T2/data25 已主动停止并停用，不再启动、续训或自动恢复。** 数据消融改为 [HOT3D-only A/B/C 与全量 Full 的对照](HOT3D_ONLY_ABLATION_20261107.md)。之后查询实验结果默认包含 HOT3D 三组的 steps、loss、official-v7 eval 及同预算 Full 对照；清单见 [实验跟踪配置](../conf/experiment_tracking_20261107.json)。T2 既有 checkpoint/结果保留为历史记录。

**P1–P6 独立推理目录已建立：**见 [各入口、协议、输出与待补依赖](../rebuttal_inference_20261106/README.md)。新输出统一在 global_user 的 `outputs/rebuttal_inference_20261106/`。P3/P5 已整理，P6 同 checkpoint 的四种相机输入/输出路线已实际跑完；P1/P4 状态用 `bash rebuttal_inference_20261106/status.sh` 查看。P2 参数量与速度分开；当前两张 4090 另有 IsaacLab 训练，暂不采集正式速度数字。语言盲评、RGB 估计初始化、完整基线/端到端计时仍列为未完成项。

**T4 / T6 与 HOT3D-only 的训练脚本已写好：**见 [原训练入口](REBUTTAL_TRAINING_20261106.md)和 [HOT3D 2+2+4 八卡入口](HOT3D_ONLY_ABLATION_20261107.md)。T4/T6 按 380K 配对；HOT3D 默认先 150K，与 Full 相同步数结果配对；keeper 保留 best5 和固定比较节点。

## 1. 先看要做什么：训练、推理、写作任务

**当前补 T4（semantic text）、T6（无人工连续 gap）和 HOT3D-only 三组；T0 复用现有模型，T7 复用已有消融。T2/data25 已停用。** 训练由 regression/diffusion 两种模式和随机条件 mask 构成，没有 R/G/I 三个独立训练开关。此前 T1/T5 的“纯任务开关”方案及依赖它的 T3 撤回，不计入待启动训练。

下表按资源与优先级排列。“推理/整理”项可以在多卡训练期间并行做；“扩展”项仍对应真实审稿问题，但不是默认新增训练队列。

| 顺序 / ID | 要做的具体任务 | 类型 | 已有情况与实际新增工作 | 回答哪条审稿意见 |
|---|---|---|---|---|
| 0 / T0 | 选定现有 Full checkpoint 作为新对照的基线 | 复用 + 配对核验 | Full-big 380K、470K、580K、epoch24 等权重仍在；新变体对齐其中一个预算和配方 | S/J/N：建立可解释的共同基线，不自动重训 Full |
| 1 / T4 | 保留 dual-mode 和原随机 mask 分布，只去 semantic text 内容；评估三种推理设置 | **优先多卡训练 + 推理** | 尚未确认有严格同数据、同非文本 mask、只去语义的结果；不能简单设置 `has_text=false` | **S：3 分审稿人的 semantic text ablation**；J：语义是否帮助 motion modeling |
| 2 / T6 | 关闭训练时人工连续 gap mask，其余保持相同 | **优先多卡训练 + 推理** | 操作相对明确；旧 joint-infill run 改过其他 loss，不能直接当成只改 mask 的对照 | **J：补全训练对三任务联合收益的贡献** |
| 3 / HOT3D A/B/C | HOT3D regression 无连续 gap、有 gap、dual-mode 有 gap；与全量 Full 同预算比较 | **多卡训练 + 推理** | 已有独立配置和八卡 2+2+4 入口；默认纳入后续训练/eval 汇报 | **J：额外多源数据、连续缺口和双模式训练各自的贡献** |
| 历史 / T2 | 25% 多源数据 | **用户停用，不恢复** | 已停止；已有 checkpoint/eval 仅作历史记录 | 已由 HOT3D-only 与全量对照替代当前数据消融安排 |
| 并行 / P1 | 正确、空白、错误语义文本的推理干预；增加语言遵循度 | **推理 + 评测** | 可先用现有 Full；之后复用同一评测比较 T4 | **S/G：模型是否利用文本，是否遵循指令** |
| 并行 / P2 | 参数量、模型架构对照、核心/端到端 inference speed | **轻量统计 + 单卡测量** | 已有 runtime protocol；需要实际统计和测量，并与可运行基线比较 | **E：模型复杂度、计算代价及效率**；N：架构继承与差异 |
| 并行 / P3 | 整理 8 个验证动作和 Hand-MDM 的已有生成结果 | **已有结果整理/重评分** | 两份 K=5 报告均已存在；补训练重叠说明、条件说明、区间 | G：验证视频泛化、学习式生成 baseline 不足 |
| 并行 / P4 | LatentAct 同窗口、无未来 wrist、去 GT/估计初始 MANO 对照 | **推理优先** | 先核验无 MANO0 条件能否正确解码；若需要训练分布适配，再追加训练 | G：输入权限和序列长度不公平；初始状态依赖 |
| 并行 / P5 | 整理 T7 consistency、旧双模式结果及 checkpoint/配置表 | **已有结果整理** | T7 已做；先复用原始报告/预测，说明单 seed 与代码差异；方差另补 | **N：主表与消融数字不同、无 variance**；J：已有双模式证据 |
| 并行 / P6 | 相同 checkpoint、相机输入和 mask 下评 C₀ / Cam2World | **推理/重评分** | 当前世界表两行来自不同 checkpoint，不能直接当配对比较 | N：原生世界分支的作用与较弱 WA |
| 并行 / W1 | 扩充实验 discussion，解释收益、代价与适用边界 | **写作** | 使用已有与新增结果；每段对应一个观察，不只重复数值 | **D：3 分审稿人要求讨论和研究启示** |
| 并行 / W2 | GENMO/UniHand 方法对照，Figure 3–6 引用、符号和公式修正 | **资料核对 + 写作** | 新旧组件区分；UniHand 数字标注协议未对齐 | N：novelty 与公平比较；D：presentation |
| 扩展 / P7 | 接入 CLUTCH 或 HandX 中明确指定的文本生成模型 | 推理；必要时训练 | HandX 本地代码存在；权重、训练重叠和适用性未核验。Hand-MDM 不完全替代这项 | G：缺少直接文本到手运动方法比较 |

### 审稿问题代号：不把 question 和 weakness 重复算成任务

| 代号 | 合并后的审稿问题 |
|---|---|
| **S — Semantic text** | 3 分审稿人：文本语义是否实际改善 hand motion modeling？另一位审稿人还要求 instruction adherence 指标。 |
| **E — Efficiency** | 参数量、推理速度、架构规模，以及与已有方法的计算开销比较。 |
| **D — Discussion** | 3 分审稿人：实验结果说明了什么，对未来研究有什么启示；同时修正图表引用和表述。 |
| **J — Joint tasks / data** | 两位 2 分审稿人重叠的核心问题：更多训练数据与 reconstruction / infilling / generation 联合监督分别贡献多少。question 与 weakness 共用一组证据。 |
| **G — Generation credibility** | 输入与时长公平性、GT 初始化、未见视频、文本遵循、多样性，以及文本生成 baseline。 |
| **N — Novelty / provenance** | 相比 GENMO/UniHand 的实际方法差异；native world 的作用；消融配置、checkpoint 与方差说明。 |

## 2. T0–T7 分别是什么：回答本轮具体问题

### T0：能不能用现在已有的模型？——能，优先复用

本次检查确认 `0917_xperience_holoassist_full_big_no_latentact_20260917_171017` 的以下文件仍存在：

- `checkpoints/diversity_pinned/step00380000.ckpt`：当前论文生成表使用的 380K。
- `checkpoints/eval_keep/official_v7_best3/step00470000.ckpt`：470K。
- `checkpoints/eval_keep/official_v7_best3/step00580000.ckpt`：当前 HOT3D 相机重建表使用的 580K。
- `checkpoints/epoch24-val_loss_total0.0392.ckpt`：原生 world 报告记录实际 step 520,750。

**T0 不需要因为名字出现在任务清单里就重新训练。** 先选一个现存 checkpoint 的配方和预算，新消融与它配对；例如选择 380K，就把新增训练主比较固定在同一预算，并用这个 checkpoint 补齐所需评测。不要把 380K 的生成、580K 的重建、其他 run 的补全拼成一个“同 checkpoint Full”行。

复用用于严格对照的前提是：能确认原始数据、初始化、训练代码行为、有效配置和条件 mask 分布；只看 run 名相同不够。若后来发现关键代码行为无法匹配，再补相应的 Full 配对运行，不预先要求整套重训。已有 checkpoint 只能贡献已有训练 seed，不能凭多次推理产生训练方差。

### 先纠正训练机制：不是 R/G/I 三个独立分支

本轮沿当前训练实现核对了完整条件采样调用路径，并对照论文 0917 Full-big 保存的配置：

1. [model/gen_hand.py](../model/gen_hand.py) 的 `_training_step_impl`（约 5250 行）遍历 `self.train_modes`，即 regression 和 diffusion；每个模式都调用 `prepare_batch`、`create_condition_mask(..., train=True)` 和同一 pipeline 的 forward，然后累计 loss。
2. `create_condition_mask`（约 3724 行）根据数据可用性、文本状态和随机数生成各模态/时序的 mask。观测较完整、观测整段被遮住、局部缺口等条件组合对应不同能力；训练循环不是先抽一个 reconstruction/generation/infill 标签再选择三个 loss 分支。
3. Full-big 的 `generation_sources_diffusion_only=false`，因此 `_route_training_batch_for_mode` 不按该选项排除 regression 样本；`generation_cfg_states.enabled=false`，不启用后来增加的结构化状态采样。代码中存在可选机制，不代表论文主模型用了它。
4. `validation_step` 的 `val_loss_tasks` 和 `predict` 的 reconstruction/generation 名称用于验证/推理的条件设置，不能拿它们当作训练任务选择器。数据来源标记也不能等同于每个 batch 的三个互斥任务标签。

**因此，撤回之前的 T1“只开重建任务”和 T5“只开生成任务”方案。** 那是额外设想的受限条件分布训练，模型里没有这样的现成任务开关。我之前把概念性对照说成了已有训练机制，表述不准确。关联的 T3 也撤出当前训练清单。

若以后确实要比较“观测完整的训练分布”和“混合可见性的训练分布”，应另定义具体哪些 mask 概率变化，给出实际条件覆盖/可用监督的统计，再解释为条件采样分布消融；不沿用含糊的 task-only 名称。这不是本轮默认增加的实验。

### T4：去语义内容，保留 dual-mode 和原有随机 mask

**T4 就是在同一数据、regression+diffusion、原有条件采样分布下移除语义文本内容。** 不删 text 来源视频，不把它们改成另一个任务，也不改观测条件的随机缺失模式。

当前实现中，文本既提供内容，又参与控制 mask，必须拆开处理：

- 约 3895–3927 行：先随机丢 text，再用 `visual_mask_has_text` 决定图像/特征整段 dropout；Full-big 的 `visual_mask_uses_source_text=false`，读取的是随机 dropout 后的 `has_text`。
- 约 3941–3948 行：span mask 的 `sample_scope=no_text` 使用 dropout 前保存的 `source_has_text`。
- 约 4009–4019 行：scene/camera dropout 也读取文本状态；约 4522 行的坐标条件为 `has_coord_sample = has_coord & has_text`。
- 数据层 `force_no_text=true` 不仅清空 caption/embedding，还改变 `is_reconstruction_source` 和坐标 sidecar 的处理。

所以 **`mask_text_prob=1` 或 `force_no_text=true` 不能直接作为单因素 semantic ablation**：它们会连其他条件的分布一起改掉。

正确的实验约束是：保留用于控制条件采样的原文本可用性及随机采样流程，在语义内容进入条件融合时独立屏蔽/替换它。动作语义与坐标文字混合时，应保留非语义几何信息；无法拆分则如实命名为整个文本通道消融。最终验收：同一 batch、同一随机采样下，除语义内容外，视觉、相机、场景、wrist、坐标及有效监督 mask 与 Full 一致。

### 现有 diffusion-only / regression-only：继续作为双模式消融复用

已核对现有配置与权重：

- `0913_xperience_holoassist_diffusion_only_20260914_071958` 使用 `train_modes: [diffusion]`。
- 它的 `resolved_config.yaml` 仍保留 `text120_*`、`recon120_*`，以及 diffusion 分支的连续 span mask。
- 440K 权重仍在：`checkpoints/generation_ablation_pinned/step00440000.ckpt`；也有 370K/450K 保留权重。
- 与 0910 mixed 的历史生成报告已存在；旧 420K diffusion 权重没有在本次所列目录中找到，但已有 420K 预测/报告仍可复用。

因此，**不需要重做已有 diffusion-only 实验**。它回答“加入 regression 前向/损失是否改变生成等推理能力”。它没有删除某个独立 reconstruction 任务，因为训练不是按三任务开关组织的。同理，现有 regression-only 是在随机条件 mask 下只保留 regression 前向，不能改名为只做 reconstruction。

历史 0910/0913 配方与 0917 Full-big 的容量、数据排除及训练策略不完全一致。旧模式消融优先与其原 0910 mixed 配对，不直接与 0917 Full-big 相减归因。旧 run 对当前 59 动作存在训练重叠，应使用其已有独立验证视频子集或另行审计的集合。

**排期结论：先复用旧结果回答双模式问题；撤回原 T5 的独立任务开关方案，不再把它列为默认新训练。**

### 数据消融：改用 HOT3D-only；T2 已停用

当前使用 HOT3D A/B/C 与全量 Full 的同预算比较：A/B 隔离连续缺口，B/C 隔离增加 diffusion 分支，C/Full 比较增加其他数据来源的效果。全量 regression-only 可与 B/C/Full 补齐数据来源 × 训练模式的 2×2 对照。这项比较同时改变数据量和来源多样性，回复中准确表述为额外多源训练数据的贡献。

**以下 T2/data25 内容仅保留旧设计记录，不执行、不自动重启。**

原 T2 从实际 train manifest 中按数据源分层、按原始视频/recording 抽取 25%，保留原 dual-mode、随机条件 mask 策略和模型配置。该实验曾运行，现已由用户停止。

| 数据来源 | 建议怎么取子集 |
|---|---|
| HOT3D、OakInk2、TACO、HOI4D、ARCTIC、EgoDex | 各来源分别按源视频分组抽取；同一视频的 text/recon 视图必须一起进入或退出；HOT3D raw/clip 的关联也要保留 |
| Xperience、HoloAssist | 各自按视频/recording 分组取子集；保留当前 HoloAssist 的测试动作排除规则 |
| 滑窗、sidecar 与不同文本版本 | 跟随所选源视频，不独立随机抽窗口；禁止同视频在不同视图中一边属于 25%、另一边属于 100% 外部样本 |

记录每个数据集实际保留的视频数、序列数、有效帧数和任务可用样本；25% 视频不保证恰好 25% 帧。各数据源的采样权重保持一致，归一化统计的选择规则固定并披露。如果固定沿用全量训练统计，应说明该统计依赖；若每个子集重算，报告这项伴随变化。

**这不是专门消融 Xperience/HoloAssist。** 如果另外移除这两个大来源，回答的是额外数据域/来源的贡献，不是纯数据规模；可复用相关旧 run 作背景，但需注明它们是否还有其他配置差异。

关于速度：

- **固定 optimizer steps、batch 和模型：通常不会因为数据少 75% 就快 75%。** 主体前向/反向次数没变，只是重复看到更少的视频；可能节省 I/O，但要实测。
- **固定 epochs：预计总更新数更少、可能更快，但同时改变计算预算。** 可作为快速开发结果；不能把差异完全归因于数据量。
- 最终主比较建议固定预算，另画随 step/GPU-hours 的曲线。若预算只能支持更短训练，需要同预算 Full 参考；不能用短训练 D25 对比充分训练 D100 后只谈数据收益。

原 T0 vs T2 设计用于比较相同训练方式下的数据量变化；现按用户决策改用上述 HOT3D-only 对照，不再将 T2 纳入待完成训练。

审稿人使用“大规模预训练”的表述，当前主要配置是多数据源联合训练；若没有明确的预训练→微调阶段，回复中不要把实验另说成两阶段预训练消融。

### T6：取消 mask，确实是较明确的新对照

两种训练模式都将 `f_imgseq_span_mask` 的人工连续缺口采样关闭，例如令对应 `drop_prob=0`。保留原始自然不可见帧、数据有效性 mask、其他条件 dropout、模型、loss、数据和学习率。

这里取消的是**人工连续 gap augmentation**，不是关闭全部 mask。其余整段视觉 dropout、文本/相机等条件采样保持原样，不能把所有视觉输入恢复后称为仅去掉 gap。

先用现有 T0 与新 T6 比较 HOT3D/ARCTIC infill，按 gap 长度和锚点情况分组，再报告重建和生成是否变化。旧 joint-infill 变体还改过 bbox/wrist 同步屏蔽、GO rollout loss 和噪声权重，不能当作仅开关 span mask 的现成配对。

它的实施范围相对小，但相同训练预算下仍要完成相同数量更新；“容易改”和“训练耗时短”分开考虑。

### T7：已经做过，先复用

现有正文表 7 对应 [440K consistency 报告](../../outputs/reconstruction_training_ablation/consistency_440k_official_v7_common70/summary.md)：

| Setting | Camera MPJPE | Native W | Native WA | PA-MPJPE | Accel. |
|---|---:|---:|---:|---:|---:|
| w/o consistency | 19.70 | 53.51 | 25.15 | 5.67 | 4.70 |
| w/ consistency | 19.27 | 43.40 | 18.82 | 5.74 | 4.97 |

这是已完成的证据，先写清配置和收益边界：world 明显改善，但不是全部指标都改善。目前仍未补足独立训练方差，部分训练代码指纹差异也需说明。需要多 seed 时只追加相应重复，不默认推翻现有结果重做。

有 consistency 的 0912 run 保留 440K 权重；无 consistency 的 0917 run 本次列出的权重未见 440K，其他 step 仍在。现有 440K 报告和预测可继续用于整理/重评分；如果确实需要该步新推理，再查其他归档，不能用 640K 冒充原 440K。

## 3. 推理任务的具体交付与对应审稿问题

### P1：文本干预与 instruction adherence（S/G）

先用现有 Full，在相同 scene、初始化和 seed 下测试正确语义、空语义、错误但场景可行的语义；保持坐标/物体几何和其他输入一致。之后把同一评测用于 T4。标准重建/补全仍保持其原本 text-free 的测试输入，用来测语义训练是否有迁移收益；不能临时给它们增加 GT 动作标签后替换主表。

交付：几何质量 + 文本遵循度 + 成对例子。优先使用经真实手运动验证、训练与测试视频分离的 text–motion evaluator，固定 retrieval 候选池/同义描述处理；缺少可靠 evaluator 时使用盲评并报告抽样、人数、一致性。错误文本的 hard negatives 尽量保持物体不变、改变动作。只证明输出随文本改变，不足以证明正确遵循指令。

### P2：参数量、inference speed、模型架构比较（E/N）

交付两张表，而不是只列 Transformer 层数：

1. **架构/复杂度表**：GHM、GENMO 及适用基线的 backbone、有效层数/宽度、单次回归或迭代生成、上下文长度、可训练参数、冻结模块参数、输入条件。UniHand 只填写原文可核实项，未知项不推算。比较明确哪些设计继承、哪些是手任务适配。
2. **实测速度表**：GHM 与可运行的 HandFlow/HaWoR 等重建方法、LatentAct/已接入生成方法；同硬件、相同时间范围和输出要求。报告 ms/clip、frames/s、峰值显存，分 core 和端到端；GHM 单次 regression 与 DDIM 1/2/5/10 分开。配置或输入无法匹配的项显式标注。

复用 [runtime protocol](RECONSTRUCTION_RUNTIME_BENCHMARK.md)。固定输入长度、分辨率和 batch，warmup 后 GPU 同步计时并重复；HaMeR、检测、DA3、T5、ViPE 按实际任务依赖计入端到端或单列预处理。离线整段吞吐不叫在线实时延迟；发布的速度与本地实测区分。此项无需新训大模型。

### P3/P4/P7：现有生成证据与公平比较（G）

现有 380K、K=5 报告已包含 8 个验证视频动作，单位 mm：

| 方法 | MPJPE | Global PA-MPJPE | Absolute DTW |
|---|---:|---:|---:|
| LatentAct | 88.97 | 44.15 | 72.02 |
| GHM，无未来 wrist | 54.43 | 36.72 | 33.71 |
| GHM，有未来 wrist | 45.61 | 31.22 | 31.80 |

来源：[380K 原始报告的 summary.ours_val](../eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq/diversity_step00380000_k5_wrist_and_no_wrist/diversity_bestof.json)。8 个动作是小样本，补视频级区间；原 59 动作是 51 个训练视频动作 + 8 个验证视频动作，区别于前一阶段 52/60 候选统计。

[已有 Hand-MDM K=5 报告](../eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq/diversity_step00380000_k5_wrist_and_no_wrist/with_mdm300k_k5/diversity_bestof.json)在 59 动作上为 MPJPE 84.89、Global PA 37.28、DTW 66.48。先核验它的训练重叠、归一化、MANO0/wrist 条件和 DDPM1000 预算再引用；不把它改名为 CLUTCH 或 HandX 基线。

新推理优先补：

- LatentAct 和 GHM 的同一 30-frame 窗口，统一实际时长/采样率；另报完整动作和拼接边界指标，不让片段拼接独自决定胜负。
- GHM 无未来 wrist，分别使用首帧 RGB 估计的初始状态、完全无 MANO0。审计 token、坐标变换和解码锚点，避免 GT 通过其他路径重新进入预测；估计初始化与无初始化单列。
- 输入权限表列清 scene/RGB、text、contact、camera、MANO0、future wrist、chunk-start 更新。去掉 MANO0 不自动等于与 LatentAct 完全相同输入；无法匹配的条件明确保留差异说明。
- 验证数据分离后扩展 held-out 视频与动作。K=5 固定，报告 mean-K 质量和 diversity；root-relative pose diversity 仍含全局旋转，不能直接称为 finger-only。不能只报最佳样本或只追求较大 diversity。

若现有模型未训练过无 MANO0 条件、且不能可靠解码，需要补训练再解释该对照；在第一批多卡任务期间确认这一依赖。CLUTCH/HandX 同样先查权重与适配成本，若需要多卡训练尽早排队，避免最后才发现。

### P5/P6：旧消融复用、配置说明及 world 比较（N/J）

| 论文位置 | 实际来源 | 应如何解释 |
|---|---|---|
| 表 1 HOT3D：18.19 | 0917 Full-big 580K | 主重建配置 |
| 表 6 Mixed：20.58 | 0910 base 150K | 与 0913 regression-only 的组内模式对照，不是主表同配置 |
| 表 7 w/ consistency：19.27 | 0912 LR-warmup 440K | 与 0917 no-consistency 的配对实验 |
| 表 3 generation | 0917 Full-big 380K | 父目录含 350K，但实际不是 350K |
| 表 5 infill | 0910 base epoch14 | 与主重建/生成使用不同 checkpoint |

提供明确的 run/配置/step/输入/GT/mask 对照表即可回答“为什么数值不同”的事实问题；独立训练方差仍是另一项待补证据。已有 seed 可计入匹配的重复实验，但 K=5 推理和视频 bootstrap 都不能替代训练 seeds。

现有世界表 C₀ 的 **41.49/19.23** 来自 Full-big **520,750 steps**；Cam2World 的 **38.05/14.17** 来自 **450K**，并且后者推理时仍有 GT 相机条件，ViPE 只负责输出投影。新表应固定一个 checkpoint，相同 estimated-camera 输入、同 mask 下比较 C₀ 与 Cam2World；GT-camera 另列。

原生分支在 visible-frame WA 上若仍弱于 HaWoR，应讨论其生成/补全用途及 rollout 累积误差，不预设其必须全面胜出。UniHand 发表数值与本地 common70 尚未建立同 clips/同 mask 对应关系，只作为 published reference，不能声称严格同协议比较。

## 4. 写作任务：discussion 要具体回答什么（D/N）

| 讨论主题 | 应结合哪些结果 | 可以回答的研究问题 |
|---|---|---|
| 语义与几何互补 | T4 + P1 | 文本是否帮助歧义动作、是否迁移到无文本重建/补全，而不只是提供语言入口？ |
| 更多数据与统一条件训练 | HOT3D A/B/C、全量 Full/全量 regression-only、T6 | 额外数据来源、训练目标和缺口采样各自影响哪些推理能力？哪些变化只能归因于明确改动的部分？ |
| 连续缺口训练 | T6 的 gap 长度/锚点分组 | 补全收益是否局限于见过的缺口模式？对重建/生成是否有帮助或代价？ |
| 双空间与 consistency | T7、P6 | consistency 主要帮助 native world 还是 camera？为何改善 world 不代表 PA/平滑度也改善？ |
| 条件强度与生成质量 | P1/P3/P4、已有 fixed-pose+wrist 控制 | GT 初始化/wrist 提供了多少信息？accuracy、motion amplitude 与 pose diversity 如何权衡？ |
| 质量与效率 | P2 的采样步数与速度曲线 | 什么场景适合单次 regression，什么场景值得多步采样？额外条件编码成本占多少？ |

结论以实际结果为准，尤其不把“轨迹误差更低”直接写成“更真实的手部动态”，也不把更低 diversity 简单写成质量更差。给出失败模式和适用边界，让结果讨论超出重复表格数值。

同时完成：Figure 3–6 正文引用及各自观察；统一 Table/Tab.；定位修正 `Eq. equation` 与 Equation (2) 标点；将 RoPE 写为位置编码选择、双向注意力写为非因果时序设置。GENMO/UniHand 对照中分清已有组件与 GHM 的具体适配；实验能证明效用，不能自动创造不存在的新颖性。

## 5. 实际排期与预算：按真实实现补证据

1. **立即整理 T0/T7 和旧双模式证据。** 选定新增消融的配对基线，保留旧实验的原名和适用范围。
2. **当前训练：T4、T6，以及 HOT3D A/B/C。** T2 主动停用，不自动恢复。之后状态汇报包括 HOT3D 三组与已有全量/模式消融的训练和评测。
3. **撤回旧 T1/T3/T5 的独立任务训练方案。** 当前没有 R/G/I 的显式训练开关，不再据此计算新训练数量。额外条件分布消融如需开展，应先定义实际 mask 改动与对应结论。
4. **P1–P6 与 W1/W2 同步推进。** 参数/速度、已有 8 动作、生成条件公平性和结果讨论不必等新模型。P7 或无 MANO0 若需要训练，提前确认依赖。
5. **独立训练方差单独补。** 现有匹配 seed 可复用，需要方差的关键配对再追加独立训练；K=5 推理和视频 bootstrap 不等同于训练重复。

回复两位审稿人的“数据规模与三任务”问题时，应先准确解释：**GHM 通过随机条件 mask 统一覆盖重建、补全和生成的条件模式，不是分别优化三套独立任务网络/开关。** 额外多源数据由 HOT3D-only/全量对照验证；连续缺口由 A/B 和 T6 验证；regression/diffusion 由 B/C 及全量模式对照验证；语义输入由 T4 验证。每项证据只归因于它实际改变的因素。

这些实验能够把问题拆成实现中可控制的因素，但不等于已经得到“每个任务分别贡献多少”的完整因果分解。若 reviewer 仍要求单能力训练对照，应明确那需要额外定义和训练受限条件分布，不把已有 diffusion-only 改名后当成答案。

T4/T6/HOT3D 同预算下都需要相应更新次数，不能因数据少就假设相同步数必然更快。按实际 sec/step 估算 GPU-hours。

## 6. 本地依据与当前状态

更新：2026-11-07；用户已停用 T2/data25，数据消融改为 HOT3D-only 对照。已更新监控清单、仓库约定和 T2 启动拦截，并验证 HOT3D 三组 dry-run；本次没有启动训练或 GPU 推理。此前已按用户指出的随机 mask 机制修正计划并核对 Full-big 保存配置。当前源码与历史训练快照未作逐字一致性声明；外部方法发布状态未在本轮联网核验。

- [论文实验来源索引](../../iclr27-GHM/ccfa-workfiles/table_data_sources.md)、[论文实验正文](../../iclr27-GHM/sections/04_experiments.tex)。索引含历史段落，以实际源码与原始报告交叉确认。
- [Full-big 实验配置](../conf/experiment/0917_xperience_holoassist_full_big_no_latentact.yaml)、[实现与训练设置](IMPLEMENTATION_DETAILS_20260926.md)。
- [现有 regression-only 配置](../conf/experiment/0913_xperience_holoassist_regression_only.yaml)、[现有 diffusion-only 配置](../conf/experiment/0913_xperience_holoassist_diffusion_only.yaml)。
- [joint-infill 训练机制](0913_joint_infill_training.md)、[150K 双模式结果](../ccfa-workfiles/150k_mixed_vs_regression_common70_official_v7_summary.md)。
- [旧重建促进生成实验分析](RECONSTRUCTION_PROMOTES_GENERATION_20260922.md)、[HoloAssist split 与条件协议](0917_step350k_generation_evaluation_protocol.md)、[MDM 评测说明](MDM_300K_DIVERSITY_K5.md)。
