# Generation ablations: paper tables and writing notes

整理日期：2026-11-13；dual / single 修正版复测及固定首帧 GT MANO0 实验：2026-11-14。

> **最新结果见第 3 节：两模型均固定首帧 GT MANO0，仅比较 w/o wrist 与 w/ wrist。四组 1,180 次预测与评分全部完成。**

> **2026-11-14 状态更新：第一张表已完成修正版复测。** dual 380k 与 diffusion-only 370k 已完成 1,180 次全新 CUDA 预测，并使用修正后的 GT MANO 点坐标变换评分。原整段输入的 RGB、H5 帧时间、相机行号、MANO0 与 wrist 已逐项核验通过，没有使用另一个分段评测中误索引的输入缓存。**第二张 HOT3D-only / Full 表仍是旧评分结果，尚待复核，暂不直接用于论文。** [完整复测报告](../../outputs/paper_dual_single_time_aligned_20261114/report.md)另列 8-action / 7-video 子集。

本文保留归档输入协议下的 **dual vs single** 和 **HOT3D-only vs Full** 表，并在第 3 节新增最新的 **固定首帧 GT MANO0、w/o wrist / w/ wrist** 对照。各节注明各自协议，暂不纳入 wrist-only / no-text 实验。英文段落供论文改写使用，中文备注保留实验出处与解释边界。

## 前两张表的评测协议

- **评测集：**论文使用的 HoloAssist 59 actions，来自 53 个源视频；reference 为论文使用的 HaMeR pseudo-GT。
- **推理：**CUDA，FP32、TF32 enabled；DDIM = 5，η = 0，CFG = 1；inference seeds = 0, 1, 2, 3, 4。模型间匹配原始条件输入与各 seed 的初始噪声。
- **序列：**右手完整 action。第一张表的模型按原 H5 的 30 Hz 时间轴生成相同长度（61–117 帧），prediction 与 GT 逐帧对应后，才在指标计算时共同重采样为 120 帧；没有分别拉伸两个不同的时间区间。PA-MPJPE 使用整条序列的一次 similarity alignment。
- **聚合：**误差先对每个 action 的 5 个 seed 取均值，再对 59 actions 等权平均；diversity 由每个 action 的 5 个生成样本计算后对 actions 平均。没有使用 best-of-K，也没有先对视频等权平均。
- **条件命名：**text-only 表示保留 text、关闭未来 wrist 条件；text + wrist 表示保留 text 并增加论文协议中的 wrist 条件。两者都保留初始 GT MANO 与 scene/contact 条件，因此这里的 “text-only” 是两种设置之间的简写，并非输入只有文本。第一张表继续使用论文原有的 scene，包括其已保存的 GT-hand depth scaling；不应与另一个无 MANO0、使用 raw DA3 的分段 benchmark 混为同一设置。
- **指标：**GO 单位为度（°），其余表中指标单位为 mm。↓ 表示误差越低越好。Wrist Div. 与 Pose Div. 分别衡量 wrist 和 wrist/root-relative pose 的生成多样性，不单独用其高低判断生成质量。

## 1. Effect of joint training on generation

### 论文段落草稿

**Effect of joint training on generation.** We additionally compare diffusion-only (single) and dual-mode (dual) checkpoints under the text-only and text + wrist generation settings in Table 3. Across both settings, dual achieves lower reference-based pose and trajectory errors, as well as lower evaluated interaction-geometry errors. However, it also exhibits lower wrist and root-relative pose diversity, revealing an accuracy–diversity trade-off. This pattern is consistent with a benefit of regression supervision for generation accuracy, although differences in model capacity, training duration, and training data prevent this comparison from isolating the effect of the training objective.

### Table 3: dual vs single

**Caption.** Generation metrics on 59 HoloAssist actions under text-only and text + wrist conditioning. Both checkpoints are evaluated using DDIM = 5 and five inference seeds. Both columns contain fresh CUDA predictions, scored with verified frame correspondence and corrected MANO-to-camera geometry. Error metrics are averaged over seeds within each action and then over actions. GO is measured in degrees; all other metrics are in millimeters. Checkpoint and training differences are detailed below.

| Setting | Metric | dual | single |
| --- | --- | ---: | ---: |
| text-only | MPJPE ↓ | **71.27** | 90.51 |
| text-only | PA-MPJPE ↓ | **35.69** | 39.56 |
| text-only | Min-Dist. ↓ | **16.10** | 22.59 |
| text-only | GO ↓ | **25.84** | 38.68 |
| text-only | Abs. DTW ↓ | **52.29** | 70.39 |
| text-only | Wrist Div. | 27.81 | 50.24 |
| text-only | Pose Div. | 10.33 | 21.86 |
| text + wrist | MPJPE ↓ | **63.47** | 81.58 |
| text + wrist | PA-MPJPE ↓ | **31.45** | 37.24 |
| text + wrist | Min-Dist. ↓ | **12.34** | 18.14 |
| text + wrist | GO ↓ | **24.05** | 36.37 |
| text + wrist | Abs. DTW ↓ | **45.94** | 60.61 |
| text + wrist | Wrist Div. | 32.24 | 53.28 |
| text + wrist | Pose Div. | 9.11 | 18.99 |

### 作者备注：模式、checkpoint 与结论范围

**single / diffusion-only 的作用：**仅使用 diffusion 训练目标学习条件生成；本表通过 diffusion 采样评测其 generation 能力。

**dual / dual-mode 的作用：**同一模型联合训练 regression 与 diffusion 模式，让 reconstruction 与 generation 共享模型。此表仍通过 diffusion 采样评测 generation；“dual” 不表示推理时将 regression 与 diffusion 两份输出取平均。

使用的 checkpoint：

- **dual：**论文 full-data dual-mode checkpoint，MLP ratio = 8，380k updates。[step00380000.ckpt](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/checkpoints/diversity_pinned/step00380000.ckpt)
- **single：**diffusion-only checkpoint，MLP ratio = 4，370k updates。[step00370000.ckpt](../../outputs/runs/0913_xperience_holoassist_diffusion_only_20260914_071958/checkpoints/eval_keep/official_v7_best3/step00370000.ckpt)

这里匹配的是**采样步数 DDIM = 5**，训练步数为 380k vs 370k。没有找到对应的 single 380k 权重，按此前约定选用邻近的 370k；这不表示 single 只训练到了 370k。

两种条件下 dual 的五项误差均低于 single，且以源视频为分组单位的配对 bootstrap 95% CI 均支持这一方向。MPJPE 分别降低 21.26%（text-only）与 22.20%（text + wrist），同时两项 diversity 均降低。这支持描述**当前 checkpoints 的准确度—多样性权衡**；不能将多样性下降直接解释为更好的生成质量。

本对照不是严格只改变训练目标的消融：MLP ratio、训练步数、训练配方及代码均有差异，而且 single 在训练中见过 59 actions 中的 50 个。因此，59-action 表应明确作为 checkpoint comparison；严格未见样本的解释需要结合另存的 8-action / 7-video 子集。五个 seed 是推理 seed，不代表五次独立训练，也不能估计训练随机性的影响。

2026-11-10 的旧流程曾复现论文归档值；这仅证明旧流程可重复。当前表使用 2026-11-14 修正版评分，不再要求与旧论文数值相同。相对上一版，text-only 的 dual / single MPJPE 从 71.40 / 90.75 更新为 71.27 / 90.51，text + wrist 从 63.56 / 81.68 更新为 63.47 / 81.58；两项 diversity 保持不变。两种条件下五项误差均更低的结论仍成立，配对 bootstrap 的 95% CI 也均支持该方向。

**本次验收：**59 actions 的 590 份归档条件全部通过 H5 时间与 RGB 对应核验；两模型共 1,180 次全新预测；实际初始噪声、原始条件和条件开关逐项配对一致；236 组评分全部完成；32 项相机／时间／指标回归测试通过。GT 修复是先在各帧相机中按 MANO 的非零 wrist pivot 解码关节，再对完整关节点作相机变换，避免遗漏局部 wrist 随相机旋转产生的偏移。

**与 reconstruction 的 Table 6 衔接：**本文件未重新核验 Table 6。若 Table 6 已支持 diffusion supervision 改善 reconstruction，可接以下句子；最终表号需随论文排版核对：

> Together with the reconstruction results in Table 6, these comparisons suggest complementary benefits of joint training: diffusion supervision benefits reconstruction, while the dual-mode checkpoint achieves better generation accuracy at the cost of lower diversity.

相较原段落中的 “Adding regression supervision reduces ...” 和 “these results show ...”，这里采用 checkpoint 层面的描述与 “suggest”，以保留上述实验差异。

## 2. Effect of training data on generation

> **旧协议结果，尚未按 2026-11-14 修正后的 GT 几何评分复核。** 以下数值和段落暂作历史参考；本次只重测第一张 dual / single 表。

### 论文段落草稿

**Effect of training data on generation.** We compare HOT3D-only and multi-source Full training using dual-mode models with an MLP ratio of 8, both evaluated at 150k training updates. Under both text-only and text + wrist conditioning, Full achieves lower MPJPE, PA-MPJPE, Min-Dist., and absolute DTW, while exhibiting higher wrist and root-relative pose diversity. GO is also lower on average, although the paired 95% confidence intervals for its differences include zero. These results support the value of multi-source training for generation on HoloAssist, subject to differences in training seeds and code versions.

### HOT3D-only vs Full（论文表号待定）

**Caption.** Effect of training data on generation over 59 HoloAssist actions. Both models use dual-mode training, an MLP ratio of 8, and 150k updates, and are evaluated with DDIM = 5 and five inference seeds. Full denotes multi-source training. GO is measured in degrees; all other metrics are in millimeters. Bold denotes the lower mean error and does not imply statistical significance.

| Setting | Metric | HOT3D-only | Full |
| --- | --- | ---: | ---: |
| text-only | MPJPE ↓ | 199.30 | **82.23** |
| text-only | PA-MPJPE ↓ | 42.66 | **37.59** |
| text-only | Min-Dist. ↓ | 152.51 | **15.18** |
| text-only | GO ↓ | 35.53 | **30.58** |
| text-only | Abs. DTW ↓ | 191.66 | **63.47** |
| text-only | Wrist Div. | 7.28 | 40.10 |
| text-only | Pose Div. | 7.84 | 14.72 |
| text + wrist | MPJPE ↓ | 199.81 | **72.87** |
| text + wrist | PA-MPJPE ↓ | 40.73 | **34.15** |
| text + wrist | Min-Dist. ↓ | 159.80 | **13.28** |
| text + wrist | GO ↓ | 35.68 | **32.84** |
| text + wrist | Abs. DTW ↓ | 195.59 | **53.59** |
| text + wrist | Wrist Div. | 5.95 | 40.32 |
| text + wrist | Pose Div. | 6.85 | 13.10 |

### 作者备注：checkpoint 与结论范围

使用的 checkpoint：

- **HOT3D-only：**dual-mode，MLP ratio = 8，150k updates，training seed = 42。[step00150000.ckpt](../../outputs/genhand_hot3d_ablation_20261107/runs/1107_hot3d_dual_span_20261107_204019_832068/checkpoints/matched_budget/step00150000.ckpt)
- **Full：**dual-mode，MLP ratio = 8，150k updates，training seed = 43。[step00150000.ckpt](../../outputs/genhand_full580_seed43_20261106/runs/1106_full_big_seed43_4gpu_580k_20261106_185228_816916/checkpoints/matched_budget/step00150000.ckpt)

本表的 Full 是新的 **150k checkpoint**，与第一张表中的论文 **380k dual checkpoint** 不同，不能将两张表中的对应列混为同一模型。

本对照匹配了训练步数、MLP ratio、global batch = 128，以及完整的 model / optimizer / scheduler 配置；但 training seed 和训练代码版本不同，HOT3D runner 还会裁去 epoch 末尾不足一次完整梯度累积的 batch，因此不宜称为完全严格的数据单变量实验。

Full 在 text-only / text + wrist 下分别降低 MPJPE 58.74% / 63.53%，降低 Abs. DTW 66.88% / 72.60%，并提高两项 diversity。这里的结论是**更低误差与更高多样性同时出现**，与第一张表的准确度—多样性权衡不同。

GO 的均值虽更低，但差值 `HOT3D-only − Full` 的配对 95% CI 为 text-only **[−2.46, 12.81]°**、text + wrist **[−3.79, 9.39]°**，均包含零，正文不应声称 GO 有明确的统计改善。置信区间使用 10,000 次按源视频分组的配对 bootstrap，并保持 action 等权。

Full 的训练数据包含其他 HoloAssist actions，但排除了这里的 59 个具体 test actions；新增来源同时改变数据量与分布。因此本结果支持多来源训练在 HoloAssist generation 上的收益，不能作为 Full 对完全未见数据集的 zero-shot 泛化证据。HOT3D-only 仅指当前模型训练数据来源，共用的预训练特征编码器与 normalization 不受此命名限定。

## 3. 固定首帧 GT MANO0：w/o wrist 与 w/ wrist（最新实验）

**两模型、两种设置都使用相同首帧 GT MANO0。** 保留 text、scene 与 contact；不使用 HaMeR 图像特征；w/ wrist 只额外提供有效的 2D wrist 轨迹。
沿用第 1 节的 dual 380k / single 370k checkpoints、59 actions / 53 videos、DDIM = 5、CFG = 1 和 seeds 0–4。四组共 1,180 次全新 CUDA 预测；236 组输入配对、实际初始噪声、评分与条件范围核验全部通过。

**本节独立协议：**首帧 raw DA3（无 GT-hand depth scaling）、bare action 文本与独立 contact 坐标；一次生成 120 帧（30 Hz），取与 H5 完全对应的 61–117 帧前缀后共同重采样评分。仅首帧 MANO 与其已知初始朝向可用，后续旋转与全部平移由模型预测。
第 1 节保留归档论文的 scene 缩放、含坐标文本与原 action 生成长度，因此两张表的变化不能仅归因于 wrist；wrist 的作用在本节内部比较。

**Caption.** Generation on 59 HoloAssist actions with a fixed first-frame MANO state, without and with 2D wrist conditioning. Both checkpoints use DDIM = 5 and inference seeds 0–4. Error metrics are averaged over seeds within each action and then over actions. GO is in degrees; the remaining metrics are in millimeters. Bold marks the lower mean error, without implying statistical significance.

| Setting | Metric | dual | single |
| --- | --- | ---: | ---: |
| w/o wrist | MPJPE ↓ | **66.48** | 74.41 |
| w/o wrist | PA-MPJPE ↓ | **33.53** | 37.10 |
| w/o wrist | Min-Dist. ↓ | 19.46 | **17.82** |
| w/o wrist | GO ↓ | **21.00** | 30.78 |
| w/o wrist | Abs. DTW ↓ | **52.92** | 56.84 |
| w/o wrist | Wrist Div. | 16.49 | 36.19 |
| w/o wrist | Pose Div. | 7.80 | 19.49 |
| w/ wrist | MPJPE ↓ | **60.38** | 67.18 |
| w/ wrist | PA-MPJPE ↓ | **30.56** | 34.69 |
| w/ wrist | Min-Dist. ↓ | **13.55** | 15.19 |
| w/ wrist | GO ↓ | **21.27** | 29.77 |
| w/ wrist | Abs. DTW ↓ | **44.27** | 46.97 |
| w/ wrist | Wrist Div. | 23.83 | 34.53 |
| w/ wrist | Pose Div. | 8.17 | 17.76 |

### 结果解释与论文段落

在同一 checkpoint 内，增加 wrist 后 dual / single 的 MPJPE 分别下降 9.18% / 9.71%；两者的 MPJPE、PA-MPJPE 与 Abs. DTW 改善均得到源视频分组配对 bootstrap 95% CI 支持。GO 没有明确改善：dual 均值略升，single 均值略降，两者区间均跨零。dual 的 Min-Dist. 降低得到区间支持，single 的该项区间跨零。

在两种 wrist 条件下，dual 的 MPJPE、PA-MPJPE 与 GO 均低于 single，且配对 95% CI 支持该方向；Abs. DTW 均值较低，但区间跨零。Min-Dist. 在 w/o wrist 下为 dual 19.46、single 17.82 mm，在 w/ wrist 下为 dual 13.55、single 15.19 mm，两个差值的区间均跨零。**不能沿用“两个设置下所有 interaction-geometry errors 都降低”的概括。** dual 的两项 diversity 在两个条件下均低于 single。

置信区间使用 10,000 次按源视频分组的配对 bootstrap，保持 action 等权；diversity 来自每个 action 的五个样本、十对组合。训练容量、步数和数据差异仍然存在，因此 wrist 是 checkpoint 内的受控推理条件对照，dual / single 是 checkpoint 对照。

**Effect of joint training and wrist conditioning on generation.** We compare dual-mode (dual) and diffusion-only (single) checkpoints with the same first-frame MANO state, scene, text, and sampling protocol. The dual checkpoint achieves lower MPJPE, PA-MPJPE, and global-orientation error under both wrist settings, together with lower wrist and root-relative pose diversity. Adding wrist conditioning reduces MPJPE, PA-MPJPE, and absolute DTW for both checkpoints. The interaction-distance results are mixed and do not establish a uniform benefit across all evaluated errors. Differences in model capacity, training duration, and training data limit attribution of the checkpoint differences to the training objective alone.

[完整报告（含 8-action / 7-video 子集）](../../outputs/generation_mano0_dual_single_wrist_20261114/report.md) · [dual / single 差值与区间](../../outputs/generation_mano0_dual_single_wrist_20261114/comparison.csv) · [wrist 效应与区间](../../outputs/generation_mano0_dual_single_wrist_20261114/wrist_effect.csv)

## 4. 数据与复现出处

第一张表来自 2026-11-14 修正版 CUDA 复测，第二张表保留 2026-11-11 的旧评分。两表均取各自文件的 `subset = all59`，保留两位小数；不混入 CPU、DDIM = 2、62-action 或 wrist-only 的结果。

- **dual vs single（修正版）：**[comparison.csv](../../outputs/paper_dual_single_time_aligned_20261114/comparison.csv)、[protocol.json](../../outputs/paper_dual_single_time_aligned_20261114/protocol.json)、[时间与输入审计](../../outputs/paper_dual_single_time_aligned_20261114/original_input_time_audit.json)、[验收记录](../../outputs/paper_dual_single_time_aligned_20261114/acceptance_audit.json)、[回归测试](../../outputs/paper_dual_single_time_aligned_20261114/regression_tests.log)、[完整报告](../../outputs/paper_dual_single_time_aligned_20261114/report.md)。`comparison.csv` 同时保存旧值及新旧差异；[上一版论文笔记](../../outputs/paper_dual_single_time_aligned_20261114/paper_notes_before_update.md)保留旧表。
- **HOT3D-only vs Full：**[comparison.csv](../../outputs/hot3d_vs_full_generation150_cuda_20261111/comparison.csv)、[protocol.json](../../outputs/hot3d_vs_full_generation150_cuda_20261111/protocol.json)、[acceptance_audit.json](../../outputs/hot3d_vs_full_generation150_cuda_20261111/acceptance_audit.json)、[table_all59.tex](../../outputs/hot3d_vs_full_generation150_cuda_20261111/table_all59.tex)。

- **固定首帧 GT MANO0（最新）：**[comparison.csv](../../outputs/generation_mano0_dual_single_wrist_20261114/comparison.csv)、[wrist_effect.csv](../../outputs/generation_mano0_dual_single_wrist_20261114/wrist_effect.csv)、[protocol.json](../../outputs/generation_mano0_dual_single_wrist_20261114/protocol.json)、[acceptance_audit.json](../../outputs/generation_mano0_dual_single_wrist_20261114/acceptance_audit.json)。

三份 `comparison.csv` 另存 `video_holdout8` 子集；该子集实际为 **8 actions / 7 videos**，本文未另外展开成表。
